"""Full stationary-velocity parameterisation of the existing GCR-SVF model.

This module changes no trainable module.  The TransMorph registration head and
both refinement heads keep their original tensors; their three-channel outputs
are interpreted as stationary velocities and integrated before composition.
"""
from __future__ import annotations

import torch

from gcr.svf_variants import (
    DEFAULT_INTEGRATION_STEPS,
    GCRSVFVariant,
    integrate_stationary_velocity,
)
from TransMorph.models.ldrnet import resize_flow


class GCRFullSVFVariant(GCRSVFVariant):
    """GCR Joint+GE with an integrated backbone and integrated refinements."""

    def forward(self, value, return_aux=False):
        moving, fixed = value[:, :1], value[:, 3:4]
        _, backbone_velocity = self.baseline(value)
        with torch.cuda.amp.autocast(enabled=False):
            backbone_velocity = backbone_velocity.float()
            initial_flow = integrate_stationary_velocity(
                backbone_velocity, self.n_steps, self.full_warp)

        moving_half, moving_quarter = self.features(moving)
        fixed_half, fixed_quarter = self.features(fixed)
        moving_quarter, ge_mq = self.enhance_quarter(moving_quarter)
        fixed_quarter, ge_fq = self.enhance_quarter(fixed_quarter)
        moving_half, ge_mh = self.enhance_half(moving_half)
        fixed_half, ge_fh = self.enhance_half(fixed_half)

        flow_quarter = resize_flow(initial_flow, self.size_quarter)
        flow_quarter, increment_quarter, aux_quarter = self.level_quarter(
            moving_quarter, fixed_quarter, flow_quarter,
            self.refinement_enabled, return_aux)
        increment_quarter_full = resize_flow(increment_quarter, self.image_size)
        current_full = self.compose_full(initial_flow, increment_quarter_full)

        flow_half = resize_flow(current_full, self.size_half)
        flow_half, increment_half, aux_half = self.level_half(
            moving_half, fixed_half, flow_half,
            self.refinement_enabled, return_aux)
        increment_half_full = resize_flow(increment_half, self.image_size)
        final_flow = self.compose_full(current_full, increment_half_full)
        warped = self.full_warp(moving, final_flow)
        self.last_residuals_full = (increment_quarter_full, increment_half_full)

        if not return_aux:
            return warped, final_flow
        return warped, final_flow, {
            "backbone_velocity": backbone_velocity,
            "baseline_flow": initial_flow,
            "integrated_backbone_flow": initial_flow,
            "coarse_composed_full": current_full,
            "scale_1_4": aux_quarter,
            "scale_1_2": aux_half,
            "velocity_1_4": aux_quarter["velocity"],
            "velocity_1_2": aux_half["velocity"],
            "increment_1_4_full": increment_quarter_full,
            "increment_1_2_full": increment_half_full,
            "residual_1_4_full": increment_quarter_full,
            "residual_1_2_full": increment_half_full,
            "ge_residual_1_4_moving": ge_mq,
            "ge_residual_1_4_fixed": ge_fq,
            "ge_residual_1_2_moving": ge_mh,
            "ge_residual_1_2_fixed": ge_fh,
            "moving_feature_1_4": moving_quarter,
            "fixed_feature_1_4": fixed_quarter,
            "moving_feature_1_2": moving_half,
            "fixed_feature_1_2": fixed_half,
            "integration_steps": self.n_steps,
        }


def build_fullsvf_model(device, image_size=(128, 128, 160),
                        n_steps=DEFAULT_INTEGRATION_STEPS):
    from gcr.backbones import HaNSegGCRGE, ThreeChannelBackbone, transmorph_three_channel

    baseline = ThreeChannelBackbone(transmorph_three_channel(device, image_size))
    core = GCRFullSVFVariant(baseline, "joint_ge", tuple(image_size), n_steps)

    class PackedFullSVF(torch.nn.Module):
        pack = staticmethod(HaNSegGCRGE.pack)

        def __init__(self, value):
            super().__init__()
            self.core = value

        def forward(self, value, return_aux=False):
            return self.core(self.pack(value), return_aux=return_aux)

    return PackedFullSVF(core).to(device)
