"""Stationary-velocity parameterisation of the GCR Gaussian-correspondence refiner.

Scope of the change (audited in ``gcr_svf_audit.md``):

* Everything up to and including ``aux["predicted_residual"]`` is produced by the
  unmodified ``JointRefinementLevel.forward`` / ``CorrespondenceRefinementLevel``
  code path: appearance + Gaussian local statistics, 27-candidate search,
  ``cost_regularizer``, posterior, expected offset, covariance, refiner.
* The refiner's single 3-channel output is *reinterpreted* as a stationary
  velocity field defined on that level's own voxel grid, integrated with
  scaling-and-squaring, and composed onto the current displacement.
* The full-resolution pipeline (resize of the increment, ``compose_full``,
  ``full_warp``) is inherited unchanged from ``GCRGaussianVariant``.

All fields are voxel-unit displacements/velocities in D/H/W channel order,
sampled with ``grid + flow`` and ``align_corners=True`` (the project convention).
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from gcr.e2e import GCREndToEnd
from gcr.gaussian_variants import (
    GCRGaussianVariant,
    GaussianFeatureReconstruction,
    JointRefinementLevel,
)
from TransMorph.models.ldrnet import SpatialTransformer

DEFAULT_INTEGRATION_STEPS = 7

# Cheap instrumentation consumed by the training driver.
INTEGRATION_TIMING = {"calls": 0, "seconds": 0.0}


def reset_integration_timing():
    INTEGRATION_TIMING["calls"] = 0
    INTEGRATION_TIMING["seconds"] = 0.0


def integrate_stationary_velocity(velocity, n_steps=DEFAULT_INTEGRATION_STEPS,
                                 transformer=None):
    """Integrate a stationary velocity field by scaling and squaring.

    ``u_0 = v / 2**n`` and ``u_{k+1}(x) = u_k(x) + u_k(x + u_k(x))`` sampled with
    the project SpatialTransformer (voxel units, D/H/W channels, align_corners).

    The recursion is identical to CASHNet's released ``VecInt``; the transformer
    is the audited project one rather than a private copy.
    """
    if velocity.ndim != 5 or velocity.shape[1] != 3:
        raise ValueError(f"Expected velocity [B,3,D,H,W], got {tuple(velocity.shape)}")
    n_steps = int(n_steps)
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    if transformer is None:
        transformer = SpatialTransformer(tuple(velocity.shape[2:]))
    velocity = velocity.float()
    if n_steps == 0:
        return velocity.clone()
    field = velocity / float(2 ** n_steps)
    for _ in range(n_steps):
        field = field + transformer(field, field)
    return field


class SVFRefinementLevel(JointRefinementLevel):
    """``JointRefinementLevel`` whose refiner output is a stationary velocity.

    Parameter layout, initialisation order and forward numerics of the
    correspondence path are inherited verbatim; only the step after
    ``aux["predicted_residual"]`` differs.
    """

    def __init__(self, channels, size, offset_radius=0.5,
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        super().__init__(channels, size, offset_radius)
        self.n_steps = int(n_steps)

    def forward(self, moving_feature, fixed_feature, current_flow, enabled=True,
                return_aux=False):
        # Call CorrespondenceRefinementLevel.forward directly (the next class in the
        # MRO), so the correspondence numerics are untouched and no JCPL diagnostics
        # that CASHCore does not use are evaluated.
        _, velocity, aux = super(JointRefinementLevel, self).forward(
            moving_feature, fixed_feature, current_flow, enabled, True)

        with torch.cuda.amp.autocast(enabled=False):
            current_flow = current_flow.float()
            if enabled:
                start = time.perf_counter()
                increment = integrate_stationary_velocity(velocity, self.n_steps, self.warp)
                INTEGRATION_TIMING["calls"] += 1
                INTEGRATION_TIMING["seconds"] += time.perf_counter() - start
            else:
                increment = torch.zeros_like(velocity)
            updated = self.compose(current_flow, increment)

        if aux is not None:
            aux.update({
                "velocity": velocity,
                "increment": increment,
                "updated_flow": updated,
                "applied_residual": increment,
                "integration_steps": self.n_steps,
            })
        return updated, increment, (aux if return_aux else None)


class GCRSVFVariant(GCRGaussianVariant):
    """GCR Gaussian correspondence with velocity-increment refinement stages.

    Construction mirrors ``GCRGaussianVariant.__init__`` statement for statement
    (same modules, same order, same RNG consumption) so that every shared
    parameter receives the byte-identical initialisation of the CASHCore run.
    """

    def __init__(self, baseline, mode="joint_ge", image_size=(128, 128, 160),
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        if mode not in {"joint", "ge", "joint_ge"}:
            raise ValueError(mode)
        GCREndToEnd.__init__(self, baseline, "appearance", image_size)
        self.variant_mode = mode
        if mode in {"joint", "joint_ge"}:
            quarter = SVFRefinementLevel(16, self.size_quarter, 0.5, n_steps)
            half = SVFRefinementLevel(8, self.size_half, 0.5, n_steps)
            quarter.cost_regularizer = self.level_quarter.cost_regularizer
            quarter.refiner = self.level_quarter.refiner
            half.cost_regularizer = self.level_half.cost_regularizer
            half.refiner = self.level_half.refiner
            self.level_quarter, self.level_half = quarter, half
        if mode in {"ge", "joint_ge"}:
            self.enhance_quarter = GaussianFeatureReconstruction(16)
            self.enhance_half = GaussianFeatureReconstruction(8)
        self.last_residuals_full = None
        self.n_steps = int(n_steps)

    def forward(self, value, return_aux=False):
        warped, flow, aux = super().forward(value, return_aux=True)
        if not return_aux:
            return warped, flow
        aux.update({
            "velocity_1_4": aux["scale_1_4"]["velocity"],
            "velocity_1_2": aux["scale_1_2"]["velocity"],
            "increment_1_4_full": aux["residual_1_4_full"],
            "increment_1_2_full": aux["residual_1_2_full"],
            "integration_steps": self.n_steps,
        })
        return warped, flow, aux


class HaNSegGCRSVF(nn.Module):
    """GCR-SVF on the same three-channel TransMorph backbone as the CASHCore run."""

    pack = None

    def __init__(self, device, mode="joint_ge", image_size=(128, 128, 160),
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        super().__init__()
        from gcr.backbones import HaNSegGCRGE, ThreeChannelBackbone, transmorph_three_channel

        if HaNSegGCRSVF.pack is None:
            HaNSegGCRSVF.pack = staticmethod(HaNSegGCRGE.pack)
        baseline = ThreeChannelBackbone(transmorph_three_channel(device, image_size))
        self.core = GCRSVFVariant(baseline, mode, tuple(image_size), n_steps)

    def forward(self, value, return_aux=False):
        return self.core(self.pack(value), return_aux=return_aux)


def build_svf_model(device, image_size=(128, 128, 160), n_steps=DEFAULT_INTEGRATION_STEPS):
    return HaNSegGCRSVF(device, mode="joint_ge", image_size=image_size,
                        n_steps=n_steps).to(device)


def tensor_stats(name, tensor):
    value = tensor.detach().float()
    magnitude = value.square().sum(1).sqrt()
    return {
        f"{name}_mean": float(magnitude.mean()),
        f"{name}_max": float(magnitude.max()),
        f"{name}_abs_max": float(value.abs().max()),
        f"{name}_finite": bool(torch.isfinite(value).all()),
    }
