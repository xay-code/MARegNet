"""FullFusion with zero-start multi-scale FiLM conditioning at the full level."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from gcr.full_fusion import (
    GCRFullSVF4ScaleJointGEFullFusion,
)
from gcr.svf_variants import (
    DEFAULT_INTEGRATION_STEPS,
    integrate_stationary_velocity,
)
from TransMorph.models.ldrnet import resize_flow


class GCRFullSVF4ScaleFullFusionMultiScaleFiLM(
        GCRFullSVF4ScaleJointGEFullFusion):
    """Condition the original four-channel FullFusion output with 1/8--1/2 context."""

    def __init__(self, baseline, image_size=(128, 128, 160),
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        super().__init__(baseline, image_size, n_steps)
        self.context_proj_eighth = nn.Conv3d(24, 2, 1)
        self.context_proj_quarter = nn.Conv3d(16, 2, 1)
        self.context_proj_half = nn.Conv3d(8, 2, 1)
        self.film_head = nn.Sequential(
            nn.Conv3d(6, 8, 1), nn.GELU(), nn.Conv3d(8, 8, 1))
        nn.init.zeros_(self.film_head[-1].weight)
        nn.init.zeros_(self.film_head[-1].bias)

    @staticmethod
    def _upsample(value, size):
        return F.interpolate(value, size=size, mode="trilinear", align_corners=True)

    def apply_film(self, base_feature, eighth, quarter, half):
        size = base_feature.shape[2:]
        context = torch.cat((
            self._upsample(self.context_proj_eighth(eighth), size),
            self._upsample(self.context_proj_quarter(quarter), size),
            self._upsample(self.context_proj_half(half), size),
        ), 1)
        delta_gamma, delta_beta = self.film_head(context).chunk(2, dim=1)
        conditioned = (1.0 + delta_gamma) * base_feature + delta_beta
        return conditioned, delta_gamma, delta_beta, context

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
        moving_local = self.full_features(moving)
        fixed_local = self.full_features(fixed)

        moving_eighth, ge_me = self.enhance_eighth(moving_eighth)
        fixed_eighth, ge_fe = self.enhance_eighth(fixed_eighth)
        moving_quarter, ge_mq = self.enhance_quarter(moving_quarter)
        fixed_quarter, ge_fq = self.enhance_quarter(fixed_quarter)
        moving_half, ge_mh = self.enhance_half(moving_half)
        fixed_half, ge_fh = self.enhance_half(fixed_half)

        moving_half_full = self._upsample(moving_half, self.image_size)
        fixed_half_full = self._upsample(fixed_half, self.image_size)
        moving_base = self.full_fusion(torch.cat((moving_local, moving_half_full), 1))
        fixed_base = self.full_fusion(torch.cat((fixed_local, fixed_half_full), 1))
        moving_film, gamma_m, beta_m, context_m = self.apply_film(
            moving_base, moving_eighth, moving_quarter, moving_half)
        fixed_film, gamma_f, beta_f, context_f = self.apply_film(
            fixed_base, fixed_eighth, fixed_quarter, fixed_half)
        moving_full, ge_mf = self.enhance_full(moving_film)
        fixed_full, ge_ff = self.enhance_full(fixed_film)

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

        final_flow, inc_full, aux_full = self.level_full(
            moving_full, fixed_full, after_half,
            self.refinement_enabled, return_aux)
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
            "scale_1_8": aux_eighth, "scale_1_4": aux_quarter,
            "scale_1_2": aux_half, "scale_1_1": aux_full,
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
            "moving_fullfusion_base": moving_base,
            "fixed_fullfusion_base": fixed_base,
            "moving_feature_1_1": moving_full,
            "fixed_feature_1_1": fixed_full,
            "film_context_moving": context_m,
            "film_context_fixed": context_f,
            "film_delta_gamma_moving": gamma_m,
            "film_delta_gamma_fixed": gamma_f,
            "film_delta_beta_moving": beta_m,
            "film_delta_beta_fixed": beta_f,
            "integration_steps": self.n_steps,
        }


def build_fullsvf_4scale_fullfusion_multiscale_film_model(
        device, image_size=(128, 128, 160), n_steps=DEFAULT_INTEGRATION_STEPS):
    from gcr.backbones import HaNSegGCRGE, ThreeChannelBackbone, transmorph_three_channel

    baseline = ThreeChannelBackbone(transmorph_three_channel(device, image_size))
    core = GCRFullSVF4ScaleFullFusionMultiScaleFiLM(
        baseline, tuple(image_size), n_steps)

    class PackedModel(nn.Module):
        pack = staticmethod(HaNSegGCRGE.pack)

        def __init__(self, value):
            super().__init__()
            self.core = value

        def forward(self, value, return_aux=False):
            return self.core(self.pack(value), return_aux=return_aux)

    return PackedModel(core).to(device)
