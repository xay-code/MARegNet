"""FullSVF Joint+GE with learnable posterior-uncertainty velocity residuals."""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn

from gcr.fullsvf import GCRFullSVFVariant
from gcr.svf_variants import (
    DEFAULT_INTEGRATION_STEPS,
    INTEGRATION_TIMING,
    SVFRefinementLevel,
    integrate_stationary_velocity,
)


class UncertaintyAwareSVFLevel(SVFRefinementLevel):
    """Preserve Joint correspondence and add a zero-start velocity residual."""

    def __init__(self, source: SVFRefinementLevel):
        # Transfer every existing module without reinitialising shared tensors.
        nn.Module.__init__(self)
        self.match_mode = source.match_mode
        self.warp = source.warp
        self.register_buffer("offsets", source.offsets.detach().clone(), persistent=True)
        self.cost_regularizer = source.cost_regularizer
        self.refiner = source.refiner
        self.joint_projection = source.joint_projection
        self.n_steps = source.n_steps

        # 32 refiner features + expected offset (3) + covariance (6)
        # + normalized entropy (1) + maximum posterior probability (1).
        self.uncertainty_residual = nn.Sequential(
            nn.Conv3d(43, 16, 3, padding=1), nn.GELU(),
            nn.Conv3d(16, 3, 3, padding=1),
        )
        nn.init.zeros_(self.uncertainty_residual[-1].weight)
        nn.init.zeros_(self.uncertainty_residual[-1].bias)

    def forward(self, moving_feature, fixed_feature, current_flow, enabled=True,
                return_aux=False):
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
            second_basis = torch.stack((
                offsets[:, 0].square(), offsets[:, 1].square(), offsets[:, 2].square(),
                offsets[:, 0] * offsets[:, 1], offsets[:, 0] * offsets[:, 2],
                offsets[:, 1] * offsets[:, 2]), 1)
            second = torch.einsum("bkdhw,kc->bcdhw", posterior, second_basis)
            covariance = torch.cat((
                second[:, :3] - expected.square(),
                second[:, 3:4] - expected[:, 0:1] * expected[:, 1:2],
                second[:, 4:5] - expected[:, 0:1] * expected[:, 2:3],
                second[:, 5:6] - expected[:, 1:2] * expected[:, 2:3]), 1)
            entropy = (-(posterior * torch.log(posterior + 1e-7)).sum(1, keepdim=True)
                       / math.log(float(posterior.shape[1])))
            max_probability = posterior.max(1, keepdim=True).values
            moving_warped = self.warp(moving_feature, current_flow)
            refiner_input = torch.cat((calibrated_cost, expected, covariance,
                                       current_flow, moving_warped, fixed_feature), 1)
            refinement_feature = self.refiner[:-1](refiner_input)
            base_velocity = self.refiner[-1](refinement_feature)
            residual_input = torch.cat((refinement_feature, expected, covariance,
                                        entropy, max_probability), 1)
            uncertainty_residual = self.uncertainty_residual(residual_input)
            velocity = base_velocity + uncertainty_residual
            applied_velocity = velocity if enabled else torch.zeros_like(velocity)
            if enabled:
                started = time.perf_counter()
                increment = integrate_stationary_velocity(
                    applied_velocity, self.n_steps, self.warp)
                INTEGRATION_TIMING["calls"] += 1
                INTEGRATION_TIMING["seconds"] += time.perf_counter() - started
            else:
                increment = torch.zeros_like(applied_velocity)
            updated = self.compose(current_flow, increment)

        aux = None
        if return_aux:
            aux = {
                "cost": cost, "posterior": posterior, "entropy": entropy[:, 0],
                "max_probability": max_probability[:, 0], "expected_offset": expected,
                "covariance": covariance,
                "covariance_trace": covariance[:, 0] + covariance[:, 1] + covariance[:, 2],
                "refinement_feature": refinement_feature,
                "base_velocity": base_velocity,
                "uncertainty_velocity_residual": uncertainty_residual,
                "predicted_residual": velocity, "velocity": velocity,
                "applied_residual": increment, "increment": increment,
                "current_flow": current_flow, "updated_flow": updated,
                "integration_steps": self.n_steps,
            }
        return updated, increment, aux


class GCRFullSVFUncertaintyAware(GCRFullSVFVariant):
    """Original FullSVF composition with two uncertainty-aware residual heads."""

    def __init__(self, baseline, image_size=(128, 128, 160),
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        super().__init__(baseline, "joint_ge", image_size, n_steps)
        # All FullSVF shared tensors have already been constructed. Adding heads
        # now cannot perturb their deterministic seed-42 initialisation.
        self.level_quarter = UncertaintyAwareSVFLevel(self.level_quarter)
        self.level_half = UncertaintyAwareSVFLevel(self.level_half)


def build_fullsvf_uncertainty_aware_model(device, image_size=(128, 128, 160),
                                          n_steps=DEFAULT_INTEGRATION_STEPS):
    from gcr.backbones import HaNSegGCRGE, ThreeChannelBackbone, transmorph_three_channel

    baseline = ThreeChannelBackbone(transmorph_three_channel(device, image_size))
    core = GCRFullSVFUncertaintyAware(baseline, tuple(image_size), n_steps)

    class PackedUncertaintyAware(torch.nn.Module):
        pack = staticmethod(HaNSegGCRGE.pack)

        def __init__(self, value):
            super().__init__()
            self.core = value

        def forward(self, value, return_aux=False):
            return self.core(self.pack(value), return_aux=return_aux)

    return PackedUncertaintyAware(core).to(device)
