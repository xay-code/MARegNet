"""End-to-end Gaussian/appearance correspondence refinement for TransMorph."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from TransMorph.models.dgrnet import local_statistics
from TransMorph.models.ldrnet import SpatialTransformer, resize_flow


class SharedImagePyramid(nn.Module):
    """One extractor shared by modalities, applied to each image independently."""
    def __init__(self):
        super().__init__()
        self.half_branch = nn.Sequential(
            nn.Conv3d(1, 8, 3, 2, 1), nn.GELU(),
            nn.Conv3d(8, 8, 3, 1, 1), nn.GELU(),
        )
        self.quarter_branch = nn.Sequential(
            nn.Conv3d(8, 16, 3, 2, 1), nn.GELU(),
            nn.Conv3d(16, 16, 3, 1, 1), nn.GELU(),
        )

    def forward(self, image):
        half = self.half_branch(image)
        return half, self.quarter_branch(half)


class CorrespondenceRefinementLevel(nn.Module):
    def __init__(self, channels, size, match_mode, offset_radius=0.5):
        super().__init__()
        if match_mode not in {"gaussian", "appearance"}:
            raise ValueError(match_mode)
        self.match_mode = match_mode
        self.warp = SpatialTransformer(size)
        offsets = [(dz, dy, dx) for dz in (-offset_radius, 0.0, offset_radius)
                   for dy in (-offset_radius, 0.0, offset_radius)
                   for dx in (-offset_radius, 0.0, offset_radius)]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.float32), persistent=True)
        self.cost_regularizer = nn.Sequential(
            nn.Conv3d(27, 32, 3, padding=1), nn.GELU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.GELU(),
            nn.Conv3d(32, 27, 1),
        )
        in_channels = 27 + 3 + 6 + 3 + 2 * channels
        self.refiner = nn.Sequential(
            nn.Conv3d(in_channels, 32, 3, padding=1), nn.GELU(),
            nn.Conv3d(32, 32, 3, padding=1), nn.GELU(),
            nn.Conv3d(32, 3, 3, padding=1),
        )
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def compose(self, current, residual):
        zero_sample = self.warp(current, torch.zeros_like(residual))
        return current + residual + self.warp(current, residual) - zero_sample

    def candidate_flows(self, current_flow):
        b, _, d, h, w = current_flow.shape
        current = current_flow[:, None].expand(b, 27, 3, d, h, w).reshape(b * 27, 3, d, h, w)
        residual = self.offsets.to(current).view(1, 27, 3, 1, 1, 1).expand(
            b, 27, 3, d, h, w).reshape(b * 27, 3, d, h, w)
        return self.compose(current, residual)

    def candidate_cost(self, moving_feature, fixed_feature, current_flow):
        b, c, d, h, w = moving_feature.shape
        candidate_flow = self.candidate_flows(current_flow)
        if self.match_mode == "gaussian":
            moving_a, moving_b = local_statistics(moving_feature, 3, 1e-6)
            fixed_a, fixed_b = local_statistics(fixed_feature, 3, 1e-6)
            sampled_a = self.warp(moving_a[:, None].expand(b, 27, c, d, h, w).reshape(
                b * 27, c, d, h, w), candidate_flow).view(b, 27, c, d, h, w)
            sampled_b = self.warp(moving_b[:, None].expand(b, 27, c, d, h, w).reshape(
                b * 27, c, d, h, w), candidate_flow).view(b, 27, c, d, h, w)
            return ((sampled_a - fixed_a[:, None]).square()
                    + (sampled_b - fixed_b[:, None]).square()).mean(2)
        moving_norm = F.normalize(moving_feature, p=2, dim=1, eps=1e-6)
        fixed_norm = F.normalize(fixed_feature, p=2, dim=1, eps=1e-6)
        sampled = self.warp(moving_norm[:, None].expand(b, 27, c, d, h, w).reshape(
            b * 27, c, d, h, w), candidate_flow).view(b, 27, c, d, h, w)
        return (sampled - fixed_norm[:, None]).abs().mean(2)

    def forward(self, moving_feature, fixed_feature, current_flow, enabled=True, return_aux=False):
        with torch.cuda.amp.autocast(enabled=False):
            moving_feature = moving_feature.float()
            fixed_feature = fixed_feature.float()
            current_flow = current_flow.float()
            cost = self.candidate_cost(moving_feature, fixed_feature, current_flow)
            calibrated_cost = torch.log1p(cost.clamp_min(0.0))
            logits = self.cost_regularizer(calibrated_cost)
            posterior = torch.softmax(logits, dim=1)
            offsets = self.offsets.to(posterior)
            expected = torch.einsum("bkdhw,kc->bcdhw", posterior, offsets)
            second_basis = torch.stack((offsets[:, 0].square(), offsets[:, 1].square(),
                                        offsets[:, 2].square(), offsets[:, 0] * offsets[:, 1],
                                        offsets[:, 0] * offsets[:, 2], offsets[:, 1] * offsets[:, 2]), 1)
            second = torch.einsum("bkdhw,kc->bcdhw", posterior, second_basis)
            covariance = torch.cat((second[:, :3] - expected.square(),
                                    second[:, 3:4] - expected[:, 0:1] * expected[:, 1:2],
                                    second[:, 4:5] - expected[:, 0:1] * expected[:, 2:3],
                                    second[:, 5:6] - expected[:, 1:2] * expected[:, 2:3]), 1)
            moving_warped = self.warp(moving_feature, current_flow)
            predicted = self.refiner(torch.cat((calibrated_cost, expected, covariance,
                                                current_flow, moving_warped, fixed_feature), 1))
            residual = predicted if enabled else torch.zeros_like(predicted)
            updated = self.compose(current_flow, residual)
        aux = None
        if return_aux:
            entropy = -(posterior * torch.log(posterior + 1e-7)).sum(1) / math.log(27.0)
            aux = {"cost": cost, "posterior": posterior, "entropy": entropy,
                   "expected_offset": expected, "covariance": covariance,
                   "covariance_trace": covariance[:, 0] + covariance[:, 1] + covariance[:, 2],
                   "predicted_residual": predicted, "applied_residual": residual,
                   "current_flow": current_flow, "updated_flow": updated}
        return updated, residual, aux


class GCREndToEnd(nn.Module):
    uses_moving_priors = True

    def __init__(self, baseline, match_mode, image_size=(128, 128, 160)):
        super().__init__()
        self.baseline = baseline
        self.match_mode = match_mode
        self.image_size = tuple(image_size)
        self.size_half = tuple(v // 2 for v in image_size)
        self.size_quarter = tuple(v // 4 for v in image_size)
        self.features = SharedImagePyramid()
        self.level_quarter = CorrespondenceRefinementLevel(16, self.size_quarter, match_mode, 0.5)
        self.level_half = CorrespondenceRefinementLevel(8, self.size_half, match_mode, 0.5)
        self.full_warp = baseline.spatial_trans
        self.refinement_enabled = True

    def set_refinement_enabled(self, enabled):
        self.refinement_enabled = bool(enabled)

    def compose_full(self, current, residual):
        zero_sample = self.full_warp(current, torch.zeros_like(residual))
        return current + residual + self.full_warp(current, residual) - zero_sample

    def forward(self, value, return_aux=False):
        moving, fixed = value[:, :1], value[:, 3:4]
        _, initial_flow = self.baseline(value)
        moving_half, moving_quarter = self.features(moving)
        fixed_half, fixed_quarter = self.features(fixed)
        flow_quarter = resize_flow(initial_flow.float(), self.size_quarter)
        flow_quarter, residual_quarter, aux_quarter = self.level_quarter(
            moving_quarter, fixed_quarter, flow_quarter, self.refinement_enabled, return_aux)
        residual_quarter_full = resize_flow(residual_quarter, self.image_size)
        current_full = self.compose_full(initial_flow.float(), residual_quarter_full)
        flow_half = resize_flow(current_full, self.size_half)
        flow_half, residual_half, aux_half = self.level_half(
            moving_half, fixed_half, flow_half, self.refinement_enabled, return_aux)
        residual_half_full = resize_flow(residual_half, self.image_size)
        final_flow = self.compose_full(current_full, residual_half_full)
        warped = self.full_warp(moving, final_flow)
        if return_aux:
            return warped, final_flow, {"baseline_flow": initial_flow, "scale_1_4": aux_quarter,
                                        "scale_1_2": aux_half,
                                        "residual_1_4_full": residual_quarter_full,
                                        "residual_1_2_full": residual_half_full}
        return warped, final_flow
