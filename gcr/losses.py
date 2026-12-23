"""CASHCore training loss (MIND-SSC + displacement smoothness + Dice + SDF boundary)
and the MIND-SSC descriptor used by MARegNet (pancreatic CT-CBCT protocol).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch import nn

SPACING = (1.5, 1.5, 1.5)


class MINDSSC(nn.Module):
    """Device-safe equivalent of the released CASHNet 12-channel MIND-SSC."""

    def __init__(self, radius=2, dilation=2):
        super().__init__()
        self.radius = radius
        self.dilation = dilation
        six = torch.tensor([[0, 1, 1], [1, 1, 0], [1, 0, 1], [1, 1, 2], [2, 1, 1], [1, 2, 1]])
        dist = ((six[:, None] - six[None]) ** 2).sum(-1)
        pairs = [(i, j) for i in range(6) for j in range(6) if i > j and dist[i, j] == 2]
        first = torch.zeros(12, 1, 3, 3, 3)
        second = torch.zeros_like(first)
        for k, (i, j) in enumerate(pairs):
            ai = tuple(six[i].tolist())
            bj = tuple(six[j].tolist())
            first[(k, 0) + ai] = 1
            second[(k, 0) + bj] = 1
        self.register_buffer("first", first)
        self.register_buffer("second", second)
        self.register_buffer("order", torch.tensor([6, 8, 1, 11, 2, 10, 0, 7, 9, 4, 5, 3]))

    def descriptor(self, image):
        image = image.float()
        pad_d = F.pad(image, (self.dilation,) * 6, mode="replicate")
        a = F.conv3d(pad_d, self.first, dilation=self.dilation)
        b = F.conv3d(pad_d, self.second, dilation=self.dilation)
        ssd = F.avg_pool3d(
            F.pad((a - b).square(), (self.radius,) * 6, mode="replicate"),
            2 * self.radius + 1, stride=1)
        mind = ssd - ssd.min(1, keepdim=True).values
        variance = mind.mean(1, keepdim=True)
        scale = variance.detach().mean().clamp_min(1e-6)
        variance = variance.clamp(scale * 1e-3, scale * 1e3)
        return torch.exp(-mind / variance)[:, self.order]

    def forward(self, warped, fixed, region):
        residual = (self.descriptor(warped) - self.descriptor(fixed)).square().mean(1, keepdim=True)
        region = region.float()
        return (residual * region).sum() / region.sum().clamp_min(1.0)


def model_input(batch, device):
    return torch.cat((
        batch["moving"].to(device, non_blocking=True),
        batch["moving_small_bowel"].to(device, non_blocking=True),
        batch["moving_stomach_duodenum"].to(device, non_blocking=True),
        batch["fixed"].to(device, non_blocking=True),
    ), 1)


def soft_dice(pred, target, eps=1e-5):
    dims = tuple(range(2, pred.ndim))
    return ((2 * (pred * target).sum(dims) + eps) /
            (pred.square().sum(dims) + target.square().sum(dims) + eps)).mean()


def sdf(mask, spacing=SPACING):
    """Signed distance of a binary mask (negative inside), voxel grid in mm."""
    out = []
    for item in mask.detach().cpu().numpy()[:, 0] > 0.5:
        out.append((distance_transform_edt(~item, sampling=spacing)
                    - distance_transform_edt(item, sampling=spacing)).astype(np.float32))
    return torch.from_numpy(np.stack(out))[:, None].to(mask.device)


def cashcore_loss(model, batch, device, mind):
    """CASHCore loss used in all reported experiments.

    The four scales are weighted 0.25 / 0.5 / 1.0 (1/4, 1/2, 1):
      MIND-SSC image term + displacement smoothness + foreground Dice
      + 0.001 one-sided SDF boundary term.
    """
    moving = batch["moving"].to(device)
    fixed = batch["fixed"].to(device)
    valid = batch["voi"].to(device).float()
    mm = (batch["moving_small_bowel"].to(device)
          + batch["moving_stomach_duodenum"].to(device)).clamp(0, 1)
    fm = (batch["fixed_small_bowel"].to(device)
          + batch["fixed_stomach_duodenum"].to(device)).clamp(0, 1)
    warped, flow, aux = model(model_input(batch, device), return_aux=True)
    stages = (
        (0.25, aux["scale_1_4"]["updated_flow"], model.core.level_quarter.warp),
        (0.5, aux["scale_1_2"]["updated_flow"], model.core.level_half.warp),
        (1.0, flow, model.core.full_warp),
    )
    image = flow.new_zeros(())
    smooth = flow.new_zeros(())
    seg = flow.new_zeros(())
    final_mask = None
    for weight, current, warper in stages:
        shape = current.shape[2:]
        moving_s = F.interpolate(moving, size=shape, mode="trilinear", align_corners=True)
        fixed_s = F.interpolate(fixed, size=shape, mode="trilinear", align_corners=True)
        valid_s = F.interpolate(valid, size=shape, mode="nearest")
        mm_s = F.interpolate(mm, size=shape, mode="nearest")
        fm_s = F.interpolate(fm, size=shape, mode="nearest")
        wm = warper(mm_s, current)
        image = image + weight * mind(warper(moving_s, current).float(), fixed_s.float(), valid_s.float())
        diffs = (current[:, :, 1:] - current[:, :, :-1],
                 current[:, :, :, 1:] - current[:, :, :, :-1],
                 current[:, :, :, :, 1:] - current[:, :, :, :, :-1])
        smooth = smooth + weight * sum(x.square().mean() for x in diffs) / 3
        seg = seg + weight * (1 - soft_dice(wm, fm_s))
        if shape == flow.shape[2:]:
            final_mask = wm
    boundary = (final_mask * sdf(fm)).mean() * 0.001
    total = image + smooth + seg + boundary
    return {"total": total, "image": image, "smooth": smooth,
            "segmentation": seg, "boundary": boundary, "warped": warped, "flow": flow}
