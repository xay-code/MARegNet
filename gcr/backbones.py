"""3-channel TransMorph backbone and the legacy GCR-GE wrapper."""

import copy

import torch
from torch import nn

from TransMorph.models.configs_TransMorph import get_3DTransMorph_config
from TransMorph.models.TransMorph import Conv3dReLU, TransMorph
from gcr.gaussian_variants import GCRGaussianVariant
from gcr.voxelmorph_dense import (
    ConvBlock,
    DECODER_FEATURES,
    VoxelMorphUNet,
)
from TransMorph.models.TransMorph import SpatialTransformer


SIZE = (96, 128, 128)


def transmorph_three_channel(device, image_size=SIZE):
    config = copy.deepcopy(get_3DTransMorph_config())
    config.img_size = tuple(image_size)
    config.in_chans = 3
    model = TransMorph(config)
    # Upstream TransMorph uses config.in_chans for Swin, but hard-codes both
    # convolutional image skips to two channels. Adapt only those input layers.
    model.c1 = Conv3dReLU(
        3, config.embed_dim // 2, 3, 1, use_batchnorm=False)
    model.c2 = Conv3dReLU(
        3, config.reg_head_chan, 3, 1, use_batchnorm=False)
    return model.to(device)


class ThreeChannelBackbone(nn.Module):
    """Expose a 3-channel TransMorph through the legacy four-slot GCR API."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def spatial_trans(self):
        return self.model.spatial_trans

    def forward(self, value):
        # Legacy slots are [moving, prior_1, prior_2, fixed]. Only one prior is used.
        return self.model(torch.cat((value[:, :2], value[:, 3:4]), dim=1))


class HaNSegGCRGE(nn.Module):
    def __init__(self, device, mode="ge", image_size=SIZE):
        super().__init__()
        if mode not in {"ge", "joint", "joint_ge"}:
            raise ValueError(mode)
        baseline = ThreeChannelBackbone(transmorph_three_channel(device, image_size))
        self.core = GCRGaussianVariant(baseline, mode, tuple(image_size))

    @staticmethod
    def pack(value):
        if value.ndim != 5 or value.shape[1] != 3:
            raise ValueError(f"Expected [B,3,D,H,W], got {tuple(value.shape)}")
        return torch.cat((value[:, :2], torch.zeros_like(value[:, :1]), value[:, 2:3]), 1)

    def forward(self, value, return_aux=False):
        return self.core(self.pack(value), return_aux=return_aux)


class HaNSegVoxelMorph(nn.Module):
    """Standard VoxelMorph-dense with only its image-input skips adapted to 3 channels."""

    def __init__(self):
        super().__init__()
        self.unet = VoxelMorphUNet()
        self.unet.encoder[0] = ConvBlock(3, 16, stride=2)
        self.unet.extra[0] = ConvBlock(DECODER_FEATURES[3] + 3, DECODER_FEATURES[4])
        self.flow = nn.Conv3d(DECODER_FEATURES[-1], 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.flow.bias)
        self.transformer = SpatialTransformer(SIZE, mode="bilinear")

    def forward(self, value):
        if value.ndim != 5 or value.shape[1] != 3:
            raise ValueError(f"Expected [B,3,D,H,W], got {tuple(value.shape)}")
        moving = value[:, :1]
        flow = self.flow(self.unet(value))
        return self.transformer(moving, flow), flow


def build(name, device):
    if name in {"TransMorph-MIND", "TransMorph-GlobalMI"}:
        return transmorph_three_channel(device)
    if name in {"GCR-GE-MIND", "GCR-GE-GlobalMI"}:
        return HaNSegGCRGE(device).to(device)
    if name == "VoxelMorph-GlobalMI":
        return HaNSegVoxelMorph().to(device)
    raise ValueError(name)
