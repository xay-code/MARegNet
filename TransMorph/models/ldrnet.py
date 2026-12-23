import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1, kernel_size=3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )


class ResidualConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels)
        self.conv2 = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(x + self.conv2(self.conv1(x)))


class SharedEncoder(nn.Module):
    def __init__(self, channels=(16, 32, 64, 128)):
        super().__init__()
        blocks = []
        in_channels = 1
        for channels_out in channels:
            blocks.append(nn.Sequential(
                ConvBlock(in_channels, channels_out, stride=2),
                ConvBlock(channels_out, channels_out),
            ))
            in_channels = channels_out
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return features


class SpatialTransformer(nn.Module):
    """Voxel-unit flow with channels ordered as D, H, W, matching TransMorph."""
    def __init__(self, size):
        super().__init__()
        vectors = [torch.arange(0, s) for s in size]
        grid = torch.stack(torch.meshgrid(vectors, indexing="ij")).unsqueeze(0).float()
        self.register_buffer("grid", grid, persistent=False)

    def forward(self, source, flow):
        new_locs = self.grid + flow
        shape = flow.shape[2:]
        normalized = []
        for axis, length in enumerate(shape):
            normalized.append(2.0 * (new_locs[:, axis] / (length - 1) - 0.5))
        grid = torch.stack(normalized, dim=-1)[..., [2, 1, 0]]
        return F.grid_sample(source, grid, mode="bilinear", padding_mode="zeros",
                             align_corners=True)


def resize_flow(flow, target_size):
    source_size = flow.shape[2:]
    resized = F.interpolate(flow, size=target_size, mode="trilinear", align_corners=True)
    scales = [
        (new - 1) / (old - 1) if old > 1 else 1.0
        for old, new in zip(source_size, target_size)
    ]
    scale = flow.new_tensor(scales).view(1, 3, 1, 1, 1)
    return resized * scale


class LocalDistributionMatchingBlock(nn.Module):
    def __init__(self, channels, use_distribution_guidance=True, stat_kernel=3, eps=1e-6):
        super().__init__()
        if stat_kernel <= 0 or stat_kernel % 2 == 0:
            raise ValueError("feature statistic kernel must be a positive odd integer")
        self.use_distribution_guidance = bool(use_distribution_guidance)
        self.stat_kernel = int(stat_kernel)
        self.eps = float(eps)
        self.match = nn.Sequential(
            ConvBlock(3 * channels, channels, kernel_size=1),
            ConvBlock(channels, channels),
        )
        if self.use_distribution_guidance:
            self.distribution = nn.Sequential(
                ConvBlock(3 * channels, channels, kernel_size=1),
                ConvBlock(channels, channels),
            )
            self.gate = nn.Conv3d(channels, channels, 1)
        else:
            self.distribution = None
            self.gate = None
        self.output = ResidualConvBlock(channels)

    def statistics(self, x):
        x = x.float()
        padding = self.stat_kernel // 2
        mean = F.avg_pool3d(x, self.stat_kernel, stride=1, padding=padding,
                            count_include_pad=True)
        second = F.avg_pool3d(x.square(), self.stat_kernel, stride=1,
                              padding=padding, count_include_pad=True)
        variance = (second - mean.square()).clamp_min(0.0)
        return mean, torch.sqrt(variance + self.eps)

    def forward(self, moving, fixed):
        match = self.match(torch.cat((moving, fixed, (moving - fixed).abs()), dim=1))
        aux = {}
        if self.use_distribution_guidance:
            mean_m, std_m = self.statistics(moving)
            mean_f, std_f = self.statistics(fixed)
            d_mean = mean_m - mean_f
            d_std = std_m - std_f
            w_map = d_mean.square() + d_std.square()
            distribution = self.distribution(torch.cat((d_mean, d_std, w_map), dim=1))
            gate = torch.sigmoid(self.gate(distribution))
            fused = match * (1.0 + gate) + distribution
            aux = {"mu_m": mean_m, "mu_f": mean_f, "sigma_m": std_m,
                   "sigma_f": std_f, "w_map": w_map, "gate": gate,
                   "distribution_feature": distribution}
        else:
            fused = match
        return self.output(fused), aux


class LDRNet(nn.Module):
    def __init__(self, image_size=(96, 128, 128), channels=(16, 32, 64, 128),
                 feature_stat_kernel=3, use_distribution_guidance=True):
        super().__init__()
        self.image_size = tuple(image_size)
        self.channels = tuple(channels)
        self.use_distribution_guidance = bool(use_distribution_guidance)
        self.encoder = SharedEncoder(channels)
        self.level_sizes = [tuple(s // (2 ** level) for s in self.image_size)
                            for level in range(1, 5)]
        self.matching = nn.ModuleList([
            LocalDistributionMatchingBlock(c, self.use_distribution_guidance,
                                           feature_stat_kernel)
            for c in channels
        ])
        self.flow_heads = nn.ModuleList([nn.Conv3d(c, 3, 3, padding=1) for c in channels])
        for head in self.flow_heads:
            nn.init.normal_(head.weight, mean=0.0, std=1e-5)
            nn.init.zeros_(head.bias)
        self.feature_warps = nn.ModuleList([SpatialTransformer(size) for size in self.level_sizes])
        self.image_warp = SpatialTransformer(self.image_size)

    def forward(self, x, return_aux=False):
        moving, fixed = x[:, :1], x[:, 1:2]
        moving_features = self.encoder(moving)
        fixed_features = self.encoder(fixed)
        flow = None
        levels = {}
        for index in reversed(range(len(self.channels))):
            moving_feature = moving_features[index]
            fixed_feature = fixed_features[index]
            if flow is not None:
                flow = resize_flow(flow, moving_feature.shape[2:])
                moving_warped = self.feature_warps[index](moving_feature, flow)
            else:
                moving_warped = moving_feature
            matched, aux = self.matching[index](moving_warped, fixed_feature)
            delta_flow = self.flow_heads[index](matched)
            flow = delta_flow if flow is None else flow + delta_flow
            levels[f"level_{index + 1}"] = {
                "moving_feature": moving_feature, "fixed_feature": fixed_feature,
                "moving_warped": moving_warped, "delta_flow": delta_flow,
                "flow": flow, **aux,
            }
        full_flow = resize_flow(flow, self.image_size)
        warped = self.image_warp(moving, full_flow)
        if return_aux:
            return warped, full_flow, {"levels": levels,
                                       "moving_features": moving_features,
                                       "fixed_features": fixed_features}
        return warped, full_flow
