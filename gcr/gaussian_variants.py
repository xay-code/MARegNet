"""Joint-cost and Gaussian-enhanced GCR variants for fair end-to-end studies."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gcr.e2e import GCREndToEnd, CorrespondenceRefinementLevel
from TransMorph.models.dgrnet import local_statistics
from TransMorph.models.ldrnet import resize_flow


def gaussian_kernel3d(channels, device=None, dtype=None):
    axis = torch.arange(-1, 2, device=device, dtype=dtype or torch.float32)
    one = torch.exp(-0.5 * axis.square())
    one = one / one.sum()
    kernel = torch.einsum("i,j,k->ijk", one, one, one)
    return kernel.view(1, 1, 3, 3, 3).repeat(channels, 1, 1, 1, 1)


def fixed_gaussian_blur(value):
    return F.conv3d(value, gaussian_kernel3d(value.shape[1], value.device, value.dtype),
                    padding=1, groups=value.shape[1])


class JointRefinementLevel(CorrespondenceRefinementLevel):
    """Appearance cost plus learned zero-start Gaussian cost contribution."""
    def __init__(self, channels, size, offset_radius=0.5):
        super().__init__(channels, size, "appearance", offset_radius)
        self.match_mode = "joint"
        self.joint_projection = nn.Conv3d(4, 1, 1)
        with torch.no_grad():
            self.joint_projection.weight.zero_()
            self.joint_projection.weight[0, 0, 0, 0, 0] = 1.0
            self.joint_projection.bias.zero_()

    def candidate_cost(self, moving_feature, fixed_feature, current_flow):
        b, c, d, h, w = moving_feature.shape
        flows = self.candidate_flows(current_flow)
        moving_norm = F.normalize(moving_feature, p=2, dim=1, eps=1e-6)
        fixed_norm = F.normalize(fixed_feature, p=2, dim=1, eps=1e-6)
        sampled_feature = self.warp(
            moving_norm[:, None].expand(b, 27, c, d, h, w).reshape(b * 27, c, d, h, w),
            flows).view(b, 27, c, d, h, w)
        appearance = (sampled_feature - fixed_norm[:, None]).abs().mean(2)

        moving_mu, moving_sigma = local_statistics(moving_feature, 3, 1e-6)
        fixed_mu, fixed_sigma = local_statistics(fixed_feature, 3, 1e-6)
        sampled_mu = self.warp(
            moving_mu[:, None].expand(b, 27, c, d, h, w).reshape(b * 27, c, d, h, w),
            flows).view(b, 27, c, d, h, w)
        sampled_sigma = self.warp(
            moving_sigma[:, None].expand(b, 27, c, d, h, w).reshape(b * 27, c, d, h, w),
            flows).view(b, 27, c, d, h, w)
        delta_mu = (sampled_mu - fixed_mu[:, None]).abs().mean(2)
        delta_sigma = (sampled_sigma - fixed_sigma[:, None]).abs().mean(2)
        wasserstein = ((sampled_mu - fixed_mu[:, None]).square()
                       + (sampled_sigma - fixed_sigma[:, None]).square()).mean(2)
        joint = torch.stack((appearance, delta_mu, delta_sigma, wasserstein), 2)
        return self.joint_projection(joint.reshape(b * 27, 4, d, h, w)).view(b, 27, d, h, w)

    def single_flow_cost(self, moving_feature, fixed_feature, flow):
        """The exact learned Joint cost for one flow, without candidate search."""
        moving_norm = F.normalize(moving_feature, p=2, dim=1, eps=1e-6)
        fixed_norm = F.normalize(fixed_feature, p=2, dim=1, eps=1e-6)
        sampled_feature = self.warp(moving_norm, flow)
        appearance = (sampled_feature - fixed_norm).abs().mean(1)
        moving_mu, moving_sigma = local_statistics(moving_feature, 3, 1e-6)
        fixed_mu, fixed_sigma = local_statistics(fixed_feature, 3, 1e-6)
        sampled_mu = self.warp(moving_mu, flow)
        sampled_sigma = self.warp(moving_sigma, flow)
        delta_mu = (sampled_mu - fixed_mu).abs().mean(1)
        delta_sigma = (sampled_sigma - fixed_sigma).abs().mean(1)
        wasserstein = ((sampled_mu - fixed_mu).square()
                       + (sampled_sigma - fixed_sigma).square()).mean(1)
        joint = torch.stack((appearance, delta_mu, delta_sigma, wasserstein), 1)
        return self.joint_projection(joint)[:, 0]

    def forward(self, moving_feature, fixed_feature, current_flow, enabled=True, return_aux=False):
        updated, residual, aux = super().forward(
            moving_feature, fixed_feature, current_flow, enabled, return_aux)
        if return_aux:
            zero = torch.nonzero((self.offsets == 0).all(1), as_tuple=False).flatten()
            if zero.numel() != 1:
                raise RuntimeError(f"Expected one zero offset, got {zero.tolist()}")
            current = aux["cost"][:, int(zero.item())]
            best = aux["cost"].min(1).values
            available = torch.relu(current - best)
            after = self.single_flow_cost(moving_feature.float(), fixed_feature.float(), updated)
            scale = current.detach().std(unbiased=False).clamp_min(1e-6)
            target = current - 0.5 * available.detach()
            jcpl_map = torch.relu(after - target) / scale
            realized = current - after
            valid_gain = available > 1e-6
            progress_ratio = realized / (available + 1e-6)
            sjcpl_map = torch.where(valid_gain, torch.relu(0.5 - progress_ratio),
                                    torch.zeros_like(progress_ratio))
            aux.update({
                "zero_offset_index": int(zero.item()), "cost_current": current,
                "cost_best": best, "available_gain": available, "energy_after": after,
                "jcpl_map": jcpl_map, "jcpl": jcpl_map.mean(), "jcpl_scale": scale,
                "realized_gain": realized, "progress_ratio": progress_ratio,
                "progress_valid": valid_gain, "sjcpl_map": sjcpl_map,
                "sjcpl": sjcpl_map.mean(),
            })
        return updated, residual, aux


class GaussianFeatureReconstruction(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reconstruction = nn.Sequential(
            nn.Conv3d(4 * channels, channels, 3, padding=1), nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1),
        )
        nn.init.zeros_(self.reconstruction[-1].weight)
        nn.init.zeros_(self.reconstruction[-1].bias)

    def forward(self, feature):
        with torch.cuda.amp.autocast(enabled=False):
            feature = feature.float()
            mean, sigma = local_statistics(feature, 3, 1e-6)
            smooth = fixed_gaussian_blur(feature)
            residual = self.reconstruction(torch.cat((feature, mean, sigma, smooth), 1))
        return feature + residual, residual


class GCRGaussianVariant(GCREndToEnd):
    """Joint-cost, GE, or their direct combination on the common GCR core."""
    def __init__(self, baseline, mode, image_size=(128, 128, 160)):
        if mode not in {"joint", "ge", "joint_ge"}:
            raise ValueError(mode)
        # Common GCR-Appearance parameters are initialized first in an identical order.
        super().__init__(baseline, "appearance", image_size)
        self.variant_mode = mode
        if mode in {"joint", "joint_ge"}:
            # Preserve all parent parameters, then append only the two joint projections.
            quarter = JointRefinementLevel(16, self.size_quarter, 0.5)
            half = JointRefinementLevel(8, self.size_half, 0.5)
            quarter.cost_regularizer = self.level_quarter.cost_regularizer
            quarter.refiner = self.level_quarter.refiner
            half.cost_regularizer = self.level_half.cost_regularizer
            half.refiner = self.level_half.refiner
            self.level_quarter, self.level_half = quarter, half
        if mode in {"ge", "joint_ge"}:
            self.enhance_quarter = GaussianFeatureReconstruction(16)
            self.enhance_half = GaussianFeatureReconstruction(8)
        self.last_residuals_full = None

    def forward(self, value, return_aux=False):
        if self.variant_mode == "joint":
            result = super().forward(value, return_aux=return_aux)
            if return_aux:
                self.last_residuals_full = (result[2]["residual_1_4_full"],
                                            result[2]["residual_1_2_full"])
            return result

        moving, fixed = value[:, :1], value[:, 3:4]
        _, initial_flow = self.baseline(value)
        moving_half, moving_quarter = self.features(moving)
        fixed_half, fixed_quarter = self.features(fixed)
        moving_quarter, ge_mq = self.enhance_quarter(moving_quarter)
        fixed_quarter, ge_fq = self.enhance_quarter(fixed_quarter)
        moving_half, ge_mh = self.enhance_half(moving_half)
        fixed_half, ge_fh = self.enhance_half(fixed_half)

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
        self.last_residuals_full = (residual_quarter_full, residual_half_full)
        if return_aux:
            return warped, final_flow, {
                "baseline_flow": initial_flow, "scale_1_4": aux_quarter, "scale_1_2": aux_half,
                "residual_1_4_full": residual_quarter_full, "residual_1_2_full": residual_half_full,
                "ge_residual_1_4_moving": ge_mq, "ge_residual_1_4_fixed": ge_fq,
                "ge_residual_1_2_moving": ge_mh, "ge_residual_1_2_fixed": ge_fh,
                "moving_feature_1_4": moving_quarter, "fixed_feature_1_4": fixed_quarter,
                "moving_feature_1_2": moving_half, "fixed_feature_1_2": fixed_half,
            }
        return warped, final_flow

    def gaussian_residual_regularization(self):
        if self.last_residuals_full is None:
            raise RuntimeError("forward must run before GR loss")
        terms = []
        for residual in self.last_residuals_full:
            smooth = fixed_gaussian_blur(residual.float())
            terms.append((residual.float() - smooth).square().sum(1).mean())
        return torch.stack(terms).mean()
