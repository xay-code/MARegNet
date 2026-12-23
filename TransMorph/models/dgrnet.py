import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy

from .ldrnet import ConvBlock, SharedEncoder, SpatialTransformer, resize_flow
from .jacobian import jacobian_determinant_dhw


def local_statistics(x, kernel_size=3, eps=1e-6):
    x = x.float()
    padding = kernel_size // 2
    mean = F.avg_pool3d(
        x, kernel_size, stride=1, padding=padding, count_include_pad=True
    )
    second = F.avg_pool3d(
        x.square(), kernel_size, stride=1, padding=padding, count_include_pad=True
    )
    variance = (second - mean.square()).clamp_min(0.0)
    return mean, torch.sqrt(variance + eps)


class DistributionGuidedCrossInteraction(nn.Module):
    """Bidirectional window attention with a local-distribution prior."""

    def __init__(self, channels, window_size=(3, 4, 4), num_heads=4):
        super().__init__()
        if channels % num_heads:
            raise ValueError(f"channels={channels} must be divisible by heads={num_heads}")
        self.channels = channels
        self.window_size = tuple(window_size)
        self.num_heads = num_heads
        prior_channels = max(channels // 4, 8)
        self.mu_projection = nn.Conv3d(channels, prior_channels, 1)
        self.sigma_projection = nn.Conv3d(channels, prior_channels, 1)
        self.q_projection = nn.Conv3d(channels, channels, 1)
        self.k_projection = nn.Conv3d(channels, channels, 1)
        self.v_projection = nn.Conv3d(channels, channels, 1)
        self.output_projection = nn.Conv3d(channels, channels, 1)
        self.raw_beta = nn.Parameter(torch.tensor(math.log(math.expm1(1.0))))
        self.gamma_m = nn.Parameter(torch.tensor(1e-3))
        self.gamma_f = nn.Parameter(torch.tensor(1e-3))

    def _partition(self, x):
        b, c, d, h, w = x.shape
        wd, wh, ww = self.window_size
        if d % wd or h % wh or w % ww:
            raise ValueError(f"feature shape {(d, h, w)} is not divisible by window {self.window_size}")
        x = x.view(b, c, d // wd, wd, h // wh, wh, w // ww, ww)
        return x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous().view(-1, wd * wh * ww, c)

    def _reverse(self, x, shape):
        b, c, d, h, w = shape
        wd, wh, ww = self.window_size
        x = x.view(b, d // wd, h // wh, w // ww, wd, wh, ww, c)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous().view(shape)

    def _heads(self, x):
        return x.view(x.shape[0], x.shape[1], self.num_heads, -1).transpose(1, 2)

    @staticmethod
    def _stats(x):
        x = x.detach().float()
        return {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}

    def forward(self, moving, fixed, moving_stats, fixed_stats, return_audit=False, return_attention=False):
        mu_m, sigma_m = moving_stats
        mu_f, sigma_f = fixed_stats
        prior_m = torch.cat((self.mu_projection(mu_m), self.sigma_projection(sigma_m)), 1)
        prior_f = torch.cat((self.mu_projection(mu_f), self.sigma_projection(sigma_f)), 1)
        p_m, p_f = self._partition(prior_m), self._partition(prior_f)
        distance = (p_m[:, :, None] - p_f[:, None, :]).square().mean(-1)
        distance_norm = distance / (distance.mean(dim=(1, 2), keepdim=True) + 1e-6)
        q_m, q_f = self._heads(self._partition(self.q_projection(moving))), self._heads(self._partition(self.q_projection(fixed)))
        k_m, k_f = self._heads(self._partition(self.k_projection(moving))), self._heads(self._partition(self.k_projection(fixed)))
        v_m, v_f = self._heads(self._partition(self.v_projection(moving))), self._heads(self._partition(self.v_projection(fixed)))
        scale = q_m.shape[-1] ** -0.5
        app_m = torch.matmul(q_m.float(), k_f.float().transpose(-2, -1)) * scale
        app_f = torch.matmul(q_f.float(), k_m.float().transpose(-2, -1)) * scale
        bias = F.softplus(self.raw_beta) * distance_norm.float()
        logits_m, logits_f = app_m - bias[:, None], app_f - bias.transpose(1, 2)[:, None]
        attention_m, attention_f = logits_m.softmax(-1), logits_f.softmax(-1)
        x_m = torch.matmul(attention_m, v_f.float()).transpose(1, 2).reshape(p_m.shape[0], p_m.shape[1], self.channels)
        x_f = torch.matmul(attention_f, v_m.float()).transpose(1, 2).reshape(p_f.shape[0], p_f.shape[1], self.channels)
        x_m = self.output_projection(self._reverse(x_m.to(moving.dtype), moving.shape))
        x_f = self.output_projection(self._reverse(x_f.to(fixed.dtype), fixed.shape))
        moving_cross, fixed_cross = moving + self.gamma_m * x_m, fixed + self.gamma_f * x_f
        audit = None
        if return_audit:
            unbiased_m, unbiased_f = app_m.softmax(-1), app_f.softmax(-1)
            entropy = -0.5 * ((attention_m * attention_m.clamp_min(1e-12).log()).sum(-1).mean() + (attention_f * attention_f.clamp_min(1e-12).log()).sum(-1).mean())
            audit = {
                "window": list(self.window_size), "tokens": p_m.shape[1],
                "q_shape": list(q_m.shape), "k_shape": list(k_f.shape), "v_shape": list(v_f.shape),
                "distance": self._stats(distance), "distance_norm": self._stats(distance_norm),
                "appearance_logits": self._stats(torch.cat((app_m.flatten(), app_f.flatten()))),
                "distribution_bias": self._stats(bias),
                "final_logits": self._stats(torch.cat((logits_m.flatten(), logits_f.flatten()))),
                "attention_entropy": float(entropy.detach()),
                "max_attention_probability_mean": float((0.5 * (attention_m.max(-1).values.mean() + attention_f.max(-1).values.mean())).detach()),
                "beta": float(F.softplus(self.raw_beta).detach()), "gamma_m": float(self.gamma_m.detach()), "gamma_f": float(self.gamma_f.detach()),
                "beta0_attention_mean_abs_difference": float(0.5 * ((attention_m - unbiased_m).abs().mean() + (attention_f - unbiased_f).abs().mean())),
                "finite": bool(torch.isfinite(distance_norm).all() and torch.isfinite(attention_m).all() and torch.isfinite(attention_f).all()),
                "distance_nonnegative": bool((distance >= 0).all()),
                "attention_row_sum_max_error": float(torch.maximum((attention_m.sum(-1) - 1).abs().max(), (attention_f.sum(-1) - 1).abs().max())),
            }
            if return_attention:
                audit["scc_tensors"] = {
                    "fixed_to_moving_attention": attention_f,
                    "fixed_to_moving_logits": logits_f,
                    "fixed_to_moving_distance_norm": distance_norm.transpose(1, 2),
                }
        return moving_cross, fixed_cross, audit


class ResidualStateBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Conv3d(in_channels, out_channels, 1, bias=False)
        self.conv1 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        residual = self.projection(x)
        return self.activation(residual + self.conv2(self.conv1(residual)))


class AppearanceMatching(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            ConvBlock(4 * channels, channels, kernel_size=1),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
        )


class DistributionProjection(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            ConvBlock(2 * channels, channels, kernel_size=1),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
        )


class DistributionMatching(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            ConvBlock(5 * channels, channels, kernel_size=1),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
        )


class CorrespondenceFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input_projection = ConvBlock(2 * channels, channels, kernel_size=1)
        self.spatial = ConvBlock(channels, channels)
        self.residual = ResidualStateBlock(channels, channels)

    def forward(self, appearance, distribution):
        x = self.input_projection(torch.cat((appearance, distribution), dim=1))
        return self.residual(self.spatial(x))


class FlowHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.features = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv3d(hidden, 3, 3, padding=1)
        nn.init.normal_(self.output.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        return self.output(self.features(x))


class ReliabilityHead(nn.Module):
    def __init__(self, channels, zero_output=False):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden, 1, 3, padding=1),
        )
        if zero_output:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class FlowEmbed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 1)
        self.net = nn.Sequential(
            nn.Conv3d(3, hidden, 1),
            nn.InstanceNorm3d(hidden, affine=True),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, 3, padding=1),
        )

    def forward(self, flow):
        return self.net(flow)


class TopologyEmbedding(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 8, 1)
        self.net = nn.Sequential(
            nn.Conv3d(1, hidden, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, risk):
        return self.net(risk)


class DeformationRefinementBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 1)
        self.input_projection = nn.Conv3d(channels + hidden, channels, 1)
        self.conv1 = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.GELU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.activation = nn.GELU()

    def forward(self, state, flow_embedding, topology_residual=None):
        projected = self.input_projection(torch.cat((state, flow_embedding), dim=1))
        if topology_residual is not None:
            projected = projected + topology_residual
        return self.activation(projected + self.conv2(self.conv1(projected)))


class RefinementFlowHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.features = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv3d(hidden, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        return self.output(self.features(x))


class RefinementReliabilityHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 1)
        self.net = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv3d(hidden, 1, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class DGRNet(nn.Module):
    VARIANTS = ("app", "dist", "full", "modgate", "refine", "toporefine", "dgci", "dgci_refine")

    def __init__(self, image_size=(96, 128, 128), channels=(16, 32, 64, 128),
                 variant="full", feature_stat_kernel=3, force_reliability=None,
                 alpha_ref=0.25, use_topology_safety=True, tau_jac=0.5,
                 topology_temperature=0.1, beta_topo=0.75, use_dgci=True,
                 modality_specific_stem=False):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got {variant!r}")
        self.image_size = tuple(image_size)
        self.channels = tuple(channels)
        self.variant = variant
        self.use_distribution = variant in ("dist", "full", "modgate", "refine", "toporefine", "dgci", "dgci_refine")
        self.use_dgci = bool(use_dgci) and variant in ("dgci", "dgci_refine")
        self.use_refinement = variant in ("refine", "toporefine", "dgci_refine")
        self.use_reliability = (
            variant in ("full", "modgate")
            if force_reliability is None else bool(force_reliability)
        )
        self.reliability_gamma = 0.5 if variant == "modgate" else None
        self.alpha_ref = float(alpha_ref)
        self.use_topology_safety = bool(use_topology_safety)
        self.tau_jac = float(tau_jac)
        self.topology_temperature = float(topology_temperature)
        self.beta_topo = float(beta_topo)
        self.feature_stat_kernel = int(feature_stat_kernel)
        self.modality_specific_stem = bool(modality_specific_stem)
        self.level_sizes = [
            tuple(s // (2 ** level) for s in self.image_size) for level in range(1, 5)
        ]

        # Common modules are created first so their initialization is identical
        # across all ablations under the same random seed.
        self.encoder = SharedEncoder(channels)
        # Preserve original parameter names; MSS adds one copied 1/2 CBCT stem.
        self.fixed_stem = (copy.deepcopy(self.encoder.blocks[0])
                           if self.modality_specific_stem else None)
        self.appearance_matching = nn.ModuleList(
            [AppearanceMatching(c) for c in channels]
        )
        self.state_encoder = ResidualStateBlock(channels[-1], channels[-1])
        self.state_refinement = nn.ModuleDict({
            str(index): ResidualStateBlock(channels[index] + channels[index + 1], channels[index])
            for index in range(len(channels) - 1)
        })
        self.flow_heads = nn.ModuleList([FlowHead(c) for c in channels])

        if self.use_reliability:
            self.reliability_heads = nn.ModuleList(
                [ReliabilityHead(c, zero_output=variant == "modgate") for c in channels]
            )
        else:
            self.reliability_heads = None

        if self.use_distribution:
            self.distribution_projection = nn.ModuleList(
                [DistributionProjection(c) for c in channels]
            )
            self.distribution_matching = nn.ModuleList(
                [DistributionMatching(c) for c in channels]
            )
            self.correspondence_fusion = nn.ModuleList(
                [CorrespondenceFusion(c) for c in channels]
            )
        else:
            self.distribution_projection = None
            self.distribution_matching = None
            self.correspondence_fusion = None

        if self.use_dgci:
            self.dgci_modules = nn.ModuleDict({
                str(index): DistributionGuidedCrossInteraction(channels[index])
                for index in (2, 3)
            })
        else:
            self.dgci_modules = None

        if self.use_refinement:
            self.flow_embeds = nn.ModuleList([FlowEmbed(c) for c in channels])
            self.refinement_blocks = nn.ModuleList(
                [DeformationRefinementBlock(c) for c in channels]
            )
            self.refinement_flow_heads = nn.ModuleList(
                [RefinementFlowHead(c) for c in channels]
            )
            self.refinement_reliability_heads = nn.ModuleList(
                [RefinementReliabilityHead(c) for c in channels]
            )
            if variant == "toporefine":
                # All v2 modules above are initialized before v3-only modules.
                self.topology_embeddings = nn.ModuleList(
                    [TopologyEmbedding(c) for c in channels]
                )
                self.topology_input_projections = nn.ModuleList([
                    nn.Conv3d(max(c // 8, 1), c, 1, bias=False) for c in channels
                ])
            else:
                self.topology_embeddings = None
                self.topology_input_projections = None
        else:
            self.flow_embeds = None
            self.refinement_blocks = None
            self.refinement_flow_heads = None
            self.refinement_reliability_heads = None
            self.topology_embeddings = None
            self.topology_input_projections = None

        self.feature_warps = nn.ModuleList(
            [SpatialTransformer(size) for size in self.level_sizes]
        )
        self.image_warp = SpatialTransformer(self.image_size)

    def common_named_parameters(self):
        optional = (
            "distribution_projection.", "distribution_matching.",
            "correspondence_fusion.", "reliability_heads.",
        )
        return [(name, parameter) for name, parameter in self.named_parameters()
                if not name.startswith(optional)]

    def encode_pair(self, moving, fixed):
        if not self.modality_specific_stem:
            return self.encoder(moving), self.encoder(fixed)
        moving_features, fixed_features = [], []
        moving = self.encoder.blocks[0](moving)
        fixed = self.fixed_stem(fixed)
        moving_features.append(moving)
        fixed_features.append(fixed)
        for block in self.encoder.blocks[1:]:
            moving = block(moving)
            fixed = block(fixed)
            moving_features.append(moving)
            fixed_features.append(fixed)
        return moving_features, fixed_features

    def forward(self, x, return_aux=False):
        moving, fixed = x[:, :1], x[:, 1:2]
        moving_features, fixed_features = self.encode_pair(moving, fixed)

        moving_distributions = [None] * len(self.channels)
        fixed_distributions = [None] * len(self.channels)
        moving_statistics = [None] * len(self.channels)
        fixed_statistics = [None] * len(self.channels)
        if self.use_distribution:
            for index, (moving_feature, fixed_feature) in enumerate(
                    zip(moving_features, fixed_features)):
                mu_m, sigma_m = local_statistics(
                    moving_feature, self.feature_stat_kernel
                )
                mu_f, sigma_f = local_statistics(
                    fixed_feature, self.feature_stat_kernel
                )
                projection = self.distribution_projection[index]
                moving_distributions[index] = projection(torch.cat((mu_m, sigma_m), dim=1))
                fixed_distributions[index] = projection(torch.cat((mu_f, sigma_f), dim=1))
                moving_statistics[index] = (mu_m, sigma_m)
                fixed_statistics[index] = (mu_f, sigma_f)

        flow = None
        previous_state = None
        levels = {}
        for index in reversed(range(len(self.channels))):
            moving_feature = moving_features[index]
            fixed_feature = fixed_features[index]
            up_flow = None if flow is None else resize_flow(flow, moving_feature.shape[2:])
            dgci_audit = None
            moving_appearance, fixed_appearance = moving_feature, fixed_feature
            if self.use_dgci and index in (2, 3):
                moving_appearance, fixed_appearance, dgci_audit = self.dgci_modules[str(index)](
                    moving_feature, fixed_feature, moving_statistics[index],
                    fixed_statistics[index], return_audit=return_aux,
                    return_attention=bool(
                        return_aux and getattr(self, "return_scc_attention", False)
                    ),
                )
            moving_warped = (
                moving_feature if up_flow is None
                else self.feature_warps[index](moving_feature, up_flow)
            )

            moving_appearance_warped = (
                moving_appearance if up_flow is None
                else self.feature_warps[index](moving_appearance, up_flow)
            )
            app_input = torch.cat((
                moving_appearance_warped, fixed_appearance,
                (moving_appearance_warped - fixed_appearance).abs(),
                moving_appearance_warped * fixed_appearance,
            ), dim=1)
            c_app = self.appearance_matching[index](app_input)
            c_dist = None
            w_map = None
            g_moving_warped = None
            if self.use_distribution:
                g_moving = moving_distributions[index]
                g_fixed = fixed_distributions[index]
                g_moving_warped = (
                    g_moving if up_flow is None
                    else self.feature_warps[index](g_moving, up_flow)
                )
                mu_mw, sigma_mw = local_statistics(
                    moving_warped, self.feature_stat_kernel
                )
                mu_f, sigma_f = fixed_statistics[index]
                delta_mu = mu_mw - mu_f
                delta_sigma = sigma_mw - sigma_f
                w_map = delta_mu.square() + delta_sigma.square()
                dist_input = torch.cat((
                    delta_mu, delta_sigma, w_map, g_moving_warped, g_fixed
                ), dim=1)
                c_dist = self.distribution_matching[index](dist_input)
                c_local = self.correspondence_fusion[index](c_app, c_dist)
            else:
                mu_mw = sigma_mw = mu_f = sigma_f = delta_mu = delta_sigma = None
                g_fixed = None
                c_local = c_app

            if previous_state is None:
                state = self.state_encoder(c_local)
            else:
                up_state = F.interpolate(
                    previous_state, size=c_local.shape[2:], mode="trilinear",
                    align_corners=True,
                )
                state = self.state_refinement[str(index)](
                    torch.cat((c_local, up_state), dim=1)
                )

            raw_delta = self.flow_heads[index](state)
            if self.use_refinement:
                alignment_delta = raw_delta
                base_flow = alignment_delta if up_flow is None else up_flow + alignment_delta
                flow_embedding = self.flow_embeds[index](base_flow)
                if self.variant == "toporefine" and self.use_topology_safety:
                    base_jacobian = jacobian_determinant_dhw(base_flow.float()).unsqueeze(1)
                    topology_risk = torch.sigmoid(
                        (self.tau_jac - base_jacobian) / self.topology_temperature
                    )
                    topology_embedding = self.topology_embeddings[index](topology_risk)
                    topology_residual = self.topology_input_projections[index](topology_embedding)
                    topology_safety = 1.0 - self.beta_topo * topology_risk
                else:
                    base_jacobian = None
                    topology_risk = None
                    topology_embedding = None
                    topology_residual = None
                    topology_safety = torch.ones_like(base_flow[:, :1])
                refinement_feature = self.refinement_blocks[index](
                    state, flow_embedding, topology_residual
                )
                refinement_delta = self.refinement_flow_heads[index](refinement_feature)
                reliability = self.refinement_reliability_heads[index](refinement_feature)
                reliability_refinement = reliability * refinement_delta
                safety_refinement = topology_safety.to(refinement_delta.dtype) * reliability_refinement
                gated_refinement = self.alpha_ref * safety_refinement
                flow = base_flow + gated_refinement
                final_jacobian = (
                    jacobian_determinant_dhw(flow.float()).unsqueeze(1)
                    if return_aux else None
                )
                modulation_gate = reliability
            else:
                alignment_delta = raw_delta
                base_flow = None
                base_jacobian = None
                final_jacobian = None
                topology_risk = None
                topology_safety = None
                topology_embedding = None
                reliability_refinement = None
                safety_refinement = None
                refinement_delta = None
                gated_refinement = None
                if self.use_reliability:
                    reliability = self.reliability_heads[index](state)
                    if self.variant == "modgate":
                        modulation_gate = 1.0 + self.reliability_gamma * (2.0 * reliability - 1.0)
                        delta = modulation_gate * raw_delta
                    else:
                        modulation_gate = reliability
                        delta = reliability * raw_delta
                else:
                    reliability = torch.ones_like(raw_delta[:, :1])
                    modulation_gate = reliability
                    delta = raw_delta
                flow = delta if up_flow is None else up_flow + delta

            if return_aux:
                levels[f"level_{index + 1}"] = {
                    "moving_feature": moving_feature,
                    "fixed_feature": fixed_feature,
                    "moving_warped": moving_warped,
                    "moving_appearance": moving_appearance,
                    "fixed_appearance": fixed_appearance,
                    "dgci_audit": dgci_audit,
                    "g_moving": moving_distributions[index],
                    "g_fixed": fixed_distributions[index],
                    "g_moving_warped": g_moving_warped,
                    "mu_mw": mu_mw, "mu_f": mu_f,
                    "sigma_mw": sigma_mw, "sigma_f": sigma_f,
                    "delta_mu": delta_mu, "delta_sigma": delta_sigma,
                    "w_map": w_map, "c_app": c_app, "c_dist": c_dist,
                    "c_local": c_local, "state": state,
                    "reliability": reliability, "raw_delta_flow": raw_delta,
                    "modulation_gate": modulation_gate,
                    "alignment_delta_flow": alignment_delta,
                    "refinement_delta_flow": refinement_delta,
                    "gated_refinement_flow": gated_refinement,
                    "base_flow": base_flow,
                    "base_jacobian": base_jacobian,
                    "final_jacobian": final_jacobian,
                    "topology_risk": topology_risk,
                    "topology_safety": topology_safety,
                    "topology_embedding": topology_embedding,
                    "reliability_refinement_flow": reliability_refinement,
                    "safety_refinement_flow": safety_refinement,
                    "delta_flow": raw_delta if self.use_refinement else delta,
                    "flow": flow,
                }
            previous_state = state

        full_flow = resize_flow(flow, self.image_size)
        warped = self.image_warp(moving, full_flow)
        if return_aux:
            return warped, full_flow, {
                "levels": levels,
                "moving_features": moving_features,
                "fixed_features": fixed_features,
                "variant": self.variant,
                "flow_update": "scaled_upsample_plus_residual",
                "reliability_gamma": self.reliability_gamma,
                "alpha_ref": self.alpha_ref,
                "use_topology_safety": self.use_topology_safety,
                "tau_jac": self.tau_jac,
                "topology_temperature": self.topology_temperature,
                "beta_topo": self.beta_topo,
                "full_base_flow": resize_flow(levels["level_1"]["base_flow"], self.image_size)
                    if self.use_refinement else None,
            }
        return warped, full_flow
