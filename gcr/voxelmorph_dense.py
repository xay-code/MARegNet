"""Standard 3D VoxelMorph-dense used by the pancreatic CT-CBCT baseline.

The U-Net feature layout follows the commonly used VoxelMorph dense CVPR
configuration.  The only project-specific component is the shared
SpatialTransformer, which keeps flow ordering and warping identical to the
TransMorph experiments in this repository.
"""
from __future__ import annotations

import torch
from torch import nn

from TransMorph.models.TransMorph import SpatialTransformer


ENCODER_FEATURES = (16, 32, 32, 32)
DECODER_FEATURES = (32, 32, 32, 32, 32, 16, 16)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))


class VoxelMorphUNet(nn.Module):
    """VoxelMorph dense U-Net with strided-convolution encoder and NN upsampling."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList()
        previous = 2
        for channels in ENCODER_FEATURES:
            self.encoder.append(ConvBlock(previous, channels, stride=2))
            previous = channels

        reversed_encoder = list(reversed(ENCODER_FEATURES))
        self.decoder = nn.ModuleList()
        for index, channels in enumerate(DECODER_FEATURES[:len(ENCODER_FEATURES)]):
            decoder_input = previous + reversed_encoder[index] if index > 0 else previous
            self.decoder.append(ConvBlock(decoder_input, channels))
            previous = channels

        previous += 2
        self.extra = nn.ModuleList()
        for channels in DECODER_FEATURES[len(ENCODER_FEATURES):]:
            self.extra.append(ConvBlock(previous, channels))
            previous = channels
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        history = [x]
        for layer in self.encoder:
            history.append(layer(history[-1]))
        x = history.pop()
        for layer in self.decoder:
            x = self.upsample(layer(x))
            x = torch.cat((x, history.pop()), dim=1)
        for layer in self.extra:
            x = layer(x)
        return x


class VoxelMorphDense(nn.Module):
    """Two-image 3D VoxelMorph producing voxel displacement in [D,H,W] order."""

    uses_moving_priors = False

    def __init__(self, inshape=(128, 128, 160)):
        super().__init__()
        self.inshape = tuple(inshape)
        self.unet = VoxelMorphUNet()
        self.flow = nn.Conv3d(DECODER_FEATURES[-1], 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.flow.bias)
        self.transformer = SpatialTransformer(self.inshape, mode="bilinear")

    def forward(self, images: torch.Tensor):
        if images.ndim != 5 or images.shape[1] != 2:
            raise ValueError(
                "VoxelMorphDense accepts exactly [moving CT, fixed CBCT]; "
                f"received shape {tuple(images.shape)}"
            )
        moving = images[:, :1]
        flow = self.flow(self.unet(images))
        warped = self.transformer(moving, flow)
        return warped, flow


def build_voxelmorph_dense(device, inshape=(128, 128, 160)):
    return VoxelMorphDense(inshape).to(device)
