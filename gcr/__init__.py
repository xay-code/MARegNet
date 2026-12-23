"""MARegNet: multi-scale Gaussian Correspondence Refinement registration.

The exposed model is the four-scale FullSVF + FullFusion + multi-scale FiLM
network used for the pancreatic CT-CBCT experiments.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from gcr.multiscale_film import build_fullsvf_4scale_fullfusion_multiscale_film_model

DEFAULT_SIZE = (128, 128, 160)
DEFAULT_INTEGRATION_STEPS = 7


class GCRFullSVFMultiScaleFiLM(nn.Module):
    """Wrapper used for training/inference.

    Input value: [moving image, moving SB mask, moving SD mask, fixed image].
    Masks are used as moving-side priors (they are zero at inference if unknown).
    """

    uses_moving_priors = True

    def __init__(self, device, image_size=DEFAULT_SIZE,
                 n_steps=DEFAULT_INTEGRATION_STEPS):
        super().__init__()
        self.core = build_fullsvf_4scale_fullfusion_multiscale_film_model(
            device, image_size, n_steps).core

    def forward(self, value, return_aux=False):
        if value.shape[1] != 4:
            raise ValueError(tuple(value.shape))
        foreground = value[:, 1:3].sum(1, keepdim=True).clamp(0, 1)
        packed = torch.cat(
            (value[:, :1], foreground, torch.zeros_like(foreground), value[:, 3:4]), 1
        )
        return self.core(packed, return_aux=return_aux)


def build_gcr_film(device, image_size=DEFAULT_SIZE, n_steps=DEFAULT_INTEGRATION_STEPS):
    return GCRFullSVFMultiScaleFiLM(device, image_size, n_steps).to(device)
