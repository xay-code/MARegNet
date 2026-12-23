"""Four-stage FullSVF UncertaintyAware-JointGE refinement."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from gcr.uncertainty_aware import (
    GCRFullSVFUncertaintyAware,
    UncertaintyAwareSVFLevel,
)
from gcr.gaussian_variants import GaussianFeatureReconstruction
from gcr.svf_variants import (
    DEFAULT_INTEGRATION_STEPS,
    SVFRefinementLevel,
    integrate_stationary_velocity,
)
from TransMorph.models.dgrnet import local_statistics
from TransMorph.models.ldrnet import resize_flow


class ChunkedUncertaintyAwareSVFLevel(UncertaintyAwareSVFLevel):
    """Exact JointGE candidate costs evaluated in candidate chunks."""

    def __init__(self, source, candidate_chunk=1):
        super().__init__(source)
        self.candidate_chunk = int(candidate_chunk)

    def _candidate_chunk_cost(self, moving_norm, fixed_norm, moving_mu,
                              moving_sigma, fixed_mu, fixed_sigma,
                              current_flow, offsets):
        b, c, d, h, w = moving_norm.shape
        k = offsets.shape[0]
        current = current_flow[:, None].expand(b, k, 3, d, h, w).reshape(
            b * k, 3, d, h, w)
        residual = offsets.view(1, k, 3, 1, 1, 1).expand(
            b, k, 3, d, h, w).reshape(b * k, 3, d, h, w)
        flows = self.compose(current, residual)

        def sample(value):
            return self.warp(value[:, None].expand(b, k, c, d, h, w).reshape(
                b * k, c, d, h, w), flows).view(b, k, c, d, h, w)

        sampled_feature = sample(moving_norm)
        sampled_mu = sample(moving_mu)
        sampled_sigma = sample(moving_sigma)
        appearance = (sampled_feature - fixed_norm[:, None]).abs().mean(2)
        delta_mu = (sampled_mu - fixed_mu[:, None]).abs().mean(2)
        delta_sigma = (sampled_sigma - fixed_sigma[:, None]).abs().mean(2)
        wasserstein = ((sampled_mu - fixed_mu[:, None]).square()
                       + (sampled_sigma - fixed_sigma[:, None]).square()).mean(2)
        joint = torch.stack((appearance, delta_mu, delta_sigma, wasserstein), 2)
        return self.joint_projection(
            joint.reshape(b * k, 4, d, h, w)).view(b, k, d, h, w)

    def candidate_cost(self, moving_feature, fixed_feature, current_flow):
        moving_norm = F.normalize(moving_feature, p=2, dim=1, eps=1e-6)
        fixed_norm = F.normalize(fixed_feature, p=2, dim=1, eps=1e-6)
        moving_mu, moving_sigma = local_statistics(moving_feature, 3, 1e-6)
        fixed_mu, fixed_sigma = local_statistics(fixed_feature, 3, 1e-6)
        costs = []
        for start in range(0, self.offsets.shape[0], self.candidate_chunk):
            offsets = self.offsets[start:start + self.candidate_chunk].to(current_flow)
            args = (moving_norm, fixed_norm, moving_mu, moving_sigma,
                    fixed_mu, fixed_sigma, current_flow, offsets)
            if torch.is_grad_enabled():
                value = checkpoint(self._candidate_chunk_cost, *args,
                                   use_reentrant=False)
            else:
                value = self._candidate_chunk_cost(*args)
            costs.append(value)
        return torch.cat(costs, 1)


class GCRFullSVF4ScaleJointGE(GCRFullSVFUncertaintyAware):
    """Add independent 1/8 and full-grid refinement stages around the baseline stages."""

    def __init__(self, baseline, image_size=(128, 128, 160),
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        super().__init__(baseline, image_size, n_steps)
        self.size_eighth = tuple(v // 8 for v in image_size)
        self.eighth_features = nn.Sequential(
            nn.Conv3d(16, 24, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(24, 24, 3, padding=1), nn.GELU(),
        )
        self.full_features = nn.Sequential(
            nn.Conv3d(1, 2, 3, padding=1), nn.GELU(),
            nn.Conv3d(2, 2, 3, padding=1), nn.GELU(),
        )
        self.enhance_eighth = GaussianFeatureReconstruction(24)
        self.enhance_full = GaussianFeatureReconstruction(2)
        eighth = SVFRefinementLevel(24, self.size_eighth, 0.5, n_steps)
        full = SVFRefinementLevel(2, self.image_size, 0.5, n_steps)
        self.level_eighth = UncertaintyAwareSVFLevel(eighth)
        self.level_full = ChunkedUncertaintyAwareSVFLevel(full, candidate_chunk=1)

    def forward(self, value, return_aux=False):
        moving, fixed = value[:, :1], value[:, 3:4]
        _, backbone_velocity = self.baseline(value)
        with torch.cuda.amp.autocast(enabled=False):
            backbone_velocity = backbone_velocity.float()
            initial_flow = integrate_stationary_velocity(
                backbone_velocity, self.n_steps, self.full_warp)

        moving_half, moving_quarter = self.features(moving)
        fixed_half, fixed_quarter = self.features(fixed)
        moving_eighth = self.eighth_features(moving_quarter)
        fixed_eighth = self.eighth_features(fixed_quarter)
        moving_full = self.full_features(moving)
        fixed_full = self.full_features(fixed)
        moving_eighth, ge_me = self.enhance_eighth(moving_eighth)
        fixed_eighth, ge_fe = self.enhance_eighth(fixed_eighth)
        moving_quarter, ge_mq = self.enhance_quarter(moving_quarter)
        fixed_quarter, ge_fq = self.enhance_quarter(fixed_quarter)
        moving_half, ge_mh = self.enhance_half(moving_half)
        fixed_half, ge_fh = self.enhance_half(fixed_half)
        moving_full, ge_mf = self.enhance_full(moving_full)
        fixed_full, ge_ff = self.enhance_full(fixed_full)

        flow_eighth = resize_flow(initial_flow, self.size_eighth)
        flow_eighth, inc_eighth, aux_eighth = self.level_eighth(
            moving_eighth, fixed_eighth, flow_eighth,
            self.refinement_enabled, return_aux)
        inc_eighth_full = resize_flow(inc_eighth, self.image_size)
        after_eighth = self.compose_full(initial_flow, inc_eighth_full)

        flow_quarter = resize_flow(after_eighth, self.size_quarter)
        flow_quarter, inc_quarter, aux_quarter = self.level_quarter(
            moving_quarter, fixed_quarter, flow_quarter,
            self.refinement_enabled, return_aux)
        inc_quarter_full = resize_flow(inc_quarter, self.image_size)
        after_quarter = self.compose_full(after_eighth, inc_quarter_full)

        flow_half = resize_flow(after_quarter, self.size_half)
        flow_half, inc_half, aux_half = self.level_half(
            moving_half, fixed_half, flow_half,
            self.refinement_enabled, return_aux)
        inc_half_full = resize_flow(inc_half, self.image_size)
        after_half = self.compose_full(after_quarter, inc_half_full)

        flow_full, inc_full, aux_full = self.level_full(
            moving_full, fixed_full, after_half,
            self.refinement_enabled, return_aux)
        final_flow = flow_full
        warped = self.full_warp(moving, final_flow)
        self.last_residuals_full = (
            inc_eighth_full, inc_quarter_full, inc_half_full, inc_full)

        if not return_aux:
            return warped, final_flow
        return warped, final_flow, {
            "backbone_velocity": backbone_velocity,
            "baseline_flow": initial_flow,
            "integrated_backbone_flow": initial_flow,
            "after_eighth_full": after_eighth,
            "coarse_composed_full": after_quarter,
            "after_half_full": after_half,
            "scale_1_8": aux_eighth,
            "scale_1_4": aux_quarter,
            "scale_1_2": aux_half,
            "scale_1_1": aux_full,
            "velocity_1_8": aux_eighth["velocity"],
            "velocity_1_4": aux_quarter["velocity"],
            "velocity_1_2": aux_half["velocity"],
            "velocity_1_1": aux_full["velocity"],
            "increment_1_8_full": inc_eighth_full,
            "increment_1_4_full": inc_quarter_full,
            "increment_1_2_full": inc_half_full,
            "increment_1_1_full": inc_full,
            "residual_1_4_full": inc_quarter_full,
            "residual_1_2_full": inc_half_full,
            "ge_residual_1_8_moving": ge_me,
            "ge_residual_1_8_fixed": ge_fe,
            "ge_residual_1_4_moving": ge_mq,
            "ge_residual_1_4_fixed": ge_fq,
            "ge_residual_1_2_moving": ge_mh,
            "ge_residual_1_2_fixed": ge_fh,
            "ge_residual_1_1_moving": ge_mf,
            "ge_residual_1_1_fixed": ge_ff,
            "integration_steps": self.n_steps,
        }


def build_fullsvf_4scale_jointge_model(
        device, image_size=(128, 128, 160), n_steps=DEFAULT_INTEGRATION_STEPS):
    from gcr.backbones import HaNSegGCRGE, ThreeChannelBackbone, transmorph_three_channel

    baseline = ThreeChannelBackbone(transmorph_three_channel(device, image_size))
    core = GCRFullSVF4ScaleJointGE(baseline, tuple(image_size), n_steps)

    class PackedModel(nn.Module):
        pack = staticmethod(HaNSegGCRGE.pack)
        def __init__(self, value):
            super().__init__(); self.core = value
        def forward(self, value, return_aux=False):
            return self.core(self.pack(value), return_aux=return_aux)

    return PackedModel(core).to(device)
