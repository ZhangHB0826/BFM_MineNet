import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=None,
        groups=1,
        act=True,
    ):
        if padding is None:
            padding = kernel_size // 2
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class DepthwiseSeparableConv(nn.Sequential):
    def __init__(self, channels):
        super().__init__(
            ConvBNAct(channels, channels, kernel_size=3, groups=channels),
            ConvBNAct(channels, channels, kernel_size=1, padding=0),
        )


class SobelEdge(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        kernel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0
        kernel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3) / 8.0
        self.register_buffer("kernel_x", kernel_x)
        self.register_buffer("kernel_y", kernel_y)
        self.eps = eps

    def forward(self, x):
        x = x.float()
        grad_x = F.conv2d(x, self.kernel_x, padding=1)
        grad_y = F.conv2d(x, self.kernel_y, padding=1)
        return torch.sqrt(grad_x.square() + grad_y.square() + self.eps)


def normalize_per_sample(x, eps=1e-6):
    min_value = x.amin(dim=(-2, -1), keepdim=True)
    max_value = x.amax(dim=(-2, -1), keepdim=True)
    return (x - min_value) / (max_value - min_value + eps)


class VegetationBoundaryPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.sobel = SobelEdge()
        self.prior_weights = nn.Parameter(torch.zeros(2))

    def forward(self, ndvi):
        ndvi = ndvi.float()
        ndvi_norm = torch.clamp((ndvi + 1.0) * 0.5, 0.0, 1.0)
        disturbance = 1.0 - ndvi_norm
        ndvi_edge = normalize_per_sample(self.sobel(ndvi_norm))
        weights = torch.softmax(self.prior_weights, dim=0)
        prior = weights[0] * disturbance + weights[1] * ndvi_edge
        prior = F.avg_pool2d(prior, kernel_size=3, stride=1, padding=1)
        return torch.clamp(prior, 0.0, 1.0)


def build_frequency_masks(height, width, cutoff, sharpness, device, dtype):
    fy = torch.fft.fftfreq(height, device=device, dtype=dtype).view(height, 1)
    fx = torch.fft.rfftfreq(width, device=device, dtype=dtype).view(1, width // 2 + 1)
    radius = torch.sqrt(fy.square() + fx.square())
    low_mask = torch.sigmoid((cutoff - radius) * sharpness)
    high_mask = 1.0 - low_mask
    return low_mask.view(1, 1, height, width // 2 + 1), high_mask.view(
        1, 1, height, width // 2 + 1
    )


class ConstrainedAdaptiveScaleSpace(nn.Module):
    def __init__(self, kernel_sizes=(3, 5, 7), router_hidden=8):
        super().__init__()
        if tuple(kernel_sizes) != (3, 5, 7):
            raise ValueError("This implementation expects 3, 5, and 7 binomial kernels.")
        self.kernel_sizes = tuple(kernel_sizes)

        for kernel_size in self.kernel_sizes:
            order = kernel_size - 1
            coefficients = torch.tensor(
                [math.comb(order, index) for index in range(kernel_size)],
                dtype=torch.float32,
            )
            coefficients = coefficients / coefficients.sum()
            self.register_buffer(
                f"kernel_{kernel_size}",
                coefficients.view(1, 1, 1, kernel_size),
            )

        self.router = nn.Sequential(
            nn.Conv2d(3, router_hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(router_hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(router_hidden, len(self.kernel_sizes), kernel_size=1),
        )
        nn.init.zeros_(self.router[-1].weight)
        with torch.no_grad():
            self.router[-1].bias.copy_(torch.tensor([-2.0, 2.0, -2.0]))

    def _separable_blur(self, x, kernel_size):
        kernel_h = getattr(self, f"kernel_{kernel_size}").to(device=x.device, dtype=x.dtype)
        channels = x.shape[1]
        padding = kernel_size // 2
        horizontal_weight = kernel_h.expand(channels, 1, 1, kernel_size).contiguous()
        vertical_weight = kernel_h.transpose(-1, -2).expand(
            channels,
            1,
            kernel_size,
            1,
        ).contiguous()

        horizontal = F.conv2d(
            F.pad(x, (padding, padding, 0, 0), mode="replicate"),
            horizontal_weight,
            groups=channels,
        )
        return F.conv2d(
            F.pad(horizontal, (0, 0, padding, padding), mode="replicate"),
            vertical_weight,
            groups=channels,
        )

    def forward(self, x, boundary_probability, vegetation_prior):
        blur3 = self._separable_blur(x, 3)
        local_frequency = normalize_per_sample(
            (x - blur3).abs().mean(dim=1, keepdim=True)
        )
        router_input = torch.cat(
            [
                local_frequency,
                boundary_probability.float().clamp(0.0, 1.0),
                vegetation_prior.float().clamp(0.0, 1.0),
            ],
            dim=1,
        )
        scale_weights = torch.softmax(self.router(router_input).float(), dim=1)

        low = scale_weights[:, 0:1] * blur3
        for scale_index, kernel_size in enumerate(self.kernel_sizes[1:], start=1):
            low = low + scale_weights[:, scale_index : scale_index + 1] * self._separable_blur(
                x,
                kernel_size,
            )
        return low, scale_weights


class BoundaryGuidedFrequencyModulation(nn.Module):
    def __init__(
        self,
        channels,
        cutoff=0.25,
        sharpness=32.0,
        use_frequency=True,
        frequency_mode="filter",
    ):
        super().__init__()
        if not 0.0 < cutoff < 0.5:
            raise ValueError("cutoff must be in (0, 0.5).")
        if frequency_mode not in ("filter", "fft"):
            raise ValueError("frequency_mode must be 'filter' or 'fft'.")

        self.use_frequency = use_frequency
        self.frequency_mode = frequency_mode
        hidden = max(16, channels // 4)
        self.edge_predictor = nn.Sequential(
            ConvBNAct(channels + 1, hidden, kernel_size=3),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        self.refine = DepthwiseSeparableConv(channels)
        self.low_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.high_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.cutoff_logit = nn.Parameter(torch.logit(torch.tensor(cutoff / 0.5)))
        self.gamma_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.1) - 1.0)))
        self.sharpness = sharpness
        self.scale_space = None
        if use_frequency and frequency_mode == "filter":
            self.scale_space = ConstrainedAdaptiveScaleSpace()

    def _cutoff(self):
        return 0.5 * torch.sigmoid(self.cutoff_logit)

    def forward(self, x, vegetation_prior):
        height, width = x.shape[-2:]
        prior = F.interpolate(
            vegetation_prior, size=(height, width), mode="bilinear", align_corners=False
        )

        edge_logits = self.edge_predictor(torch.cat([x, prior.to(dtype=x.dtype)], dim=1))
        edge_prob = torch.sigmoid(edge_logits).float()
        if not self.use_frequency:
            return x, edge_logits

        x_float = x.float()
        if self.frequency_mode == "fft":
            spectrum = torch.fft.rfft2(x_float, dim=(-2, -1), norm="ortho")
            low_mask, high_mask = build_frequency_masks(
                height,
                width,
                cutoff=self._cutoff().to(device=x.device, dtype=torch.float32),
                sharpness=self.sharpness,
                device=x.device,
                dtype=torch.float32,
            )
            low = torch.fft.irfft2(
                spectrum * low_mask, s=(height, width), dim=(-2, -1), norm="ortho"
            )
            high = torch.fft.irfft2(
                spectrum * high_mask, s=(height, width), dim=(-2, -1), norm="ortho"
            )
        else:
            low, _ = self.scale_space(x_float, edge_prob, prior.float())
            high = x_float - low

        low_scale = 1.0 + 0.1 * torch.tanh(self.low_scale.float())
        high_scale = 1.0 + 0.1 * torch.tanh(self.high_scale.float())
        boundary_gain = 1.0 + F.softplus(self.gamma_raw) * edge_prob
        modulated = low * low_scale + high * high_scale * boundary_gain
        out = x + self.refine(modulated.to(dtype=x.dtype))
        return out, edge_logits


class BoundaryGatedFuse(nn.Module):
    def __init__(self, high_channels, skip_channels, out_channels):
        super().__init__()
        self.high_proj = ConvBNAct(high_channels, out_channels, kernel_size=1, padding=0)
        self.skip_proj = ConvBNAct(skip_channels, out_channels, kernel_size=1, padding=0)
        self.boundary_gain = nn.Parameter(torch.tensor(math.log(math.exp(0.2) - 1.0)))
        self.refine = nn.Sequential(
            ConvBNAct(out_channels * 2, out_channels, kernel_size=3),
            DepthwiseSeparableConv(out_channels),
        )

    def forward(self, high_feature, skip_feature, boundary_logits):
        high_feature = F.interpolate(
            high_feature, size=skip_feature.shape[-2:], mode="bilinear", align_corners=False
        )
        high_feature = self.high_proj(high_feature)
        skip_feature = self.skip_proj(skip_feature)
        boundary = torch.sigmoid(
            F.interpolate(
                boundary_logits,
                size=skip_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        skip_feature = skip_feature * (1.0 + F.softplus(self.boundary_gain) * boundary)
        return self.refine(torch.cat([high_feature, skip_feature], dim=1))


class SelectiveStateSpaceLite(nn.Module):
    def __init__(self, channels, hidden_ratio=0.75, min_hidden=64):
        super().__init__()
        hidden_channels = max(min_hidden, int(round(channels * hidden_ratio)))
        self.in_proj = ConvBNAct(channels, hidden_channels * 2, kernel_size=1, padding=0)
        self.value_conv = ConvBNAct(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            groups=hidden_channels,
        )
        self.out_proj = ConvBNAct(
            hidden_channels,
            channels,
            kernel_size=1,
            padding=0,
            act=False,
        )
        self.decay_logit = nn.Parameter(torch.zeros(1, hidden_channels, 1, 1))
        self.res_scale_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1.0)))

    @staticmethod
    def _scan_width(x, decay):
        decay = decay.squeeze(-1)
        update = 1.0 - decay
        state = torch.zeros_like(x[..., 0])
        outputs = []
        for index in range(x.shape[-1]):
            state = decay * state + update * x[..., index]
            outputs.append(state)
        return torch.stack(outputs, dim=-1)

    def _bidirectional_width_scan(self, x, decay):
        left_to_right = self._scan_width(x, decay)
        right_to_left = torch.flip(
            self._scan_width(torch.flip(x, dims=(-1,)), decay),
            dims=(-1,),
        )
        return 0.5 * (left_to_right + right_to_left)

    def forward(self, x):
        projected = self.in_proj(x)
        value, gate = projected.chunk(2, dim=1)
        value = self.value_conv(value)
        selected = value * torch.sigmoid(gate)
        decay = torch.sigmoid(self.decay_logit).to(dtype=selected.dtype)

        horizontal = self._bidirectional_width_scan(selected, decay)
        vertical = self._bidirectional_width_scan(
            selected.transpose(-1, -2),
            decay,
        ).transpose(-1, -2)
        context = 0.5 * (horizontal + vertical)
        refined = self.out_proj(context)
        return x + F.softplus(self.res_scale_raw).to(dtype=x.dtype) * refined


class LightweightStripContextAggregation(nn.Module):
    def __init__(self, channels, hidden_ratio=0.5, min_hidden=64):
        super().__init__()
        hidden_channels = max(min_hidden, int(round(channels * hidden_ratio)))
        self.reduce = ConvBNAct(channels, hidden_channels, kernel_size=1, padding=0)
        self.horizontal_context = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(3, 1),
                padding=(1, 0),
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
        )
        self.vertical_context = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(1, 3),
                padding=(0, 1),
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU6(inplace=True),
        )
        self.context_gate = ConvBNAct(hidden_channels, channels, kernel_size=1, padding=0, act=False)
        self.local_detail = DepthwiseSeparableConv(channels)
        self.res_scale_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1.0)))

    def forward(self, x):
        height, width = x.shape[-2:]
        reduced = self.reduce(x)
        horizontal = reduced.mean(dim=3, keepdim=True)
        vertical = reduced.mean(dim=2, keepdim=True)
        horizontal = self.horizontal_context(horizontal).expand(-1, -1, height, width)
        vertical = self.vertical_context(vertical).expand(-1, -1, height, width)
        gate = torch.sigmoid(self.context_gate(horizontal + vertical))
        detail = self.local_detail(x)
        return x + F.softplus(self.res_scale_raw).to(dtype=x.dtype) * detail * gate


class BoundaryUncertaintyAttention(nn.Module):
    def __init__(self, channels, num_classes=2, guide_channels=16):
        super().__init__()
        self.num_classes = num_classes
        self.coarse_head = nn.Conv2d(channels, num_classes, kernel_size=1)
        self.guide_proj = nn.Sequential(
            ConvBNAct(3, guide_channels, kernel_size=3),
            nn.Conv2d(guide_channels, 1, kernel_size=1),
        )
        channel_hidden = max(8, channels // 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channel_hidden, kernel_size=1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(channel_hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refine = DepthwiseSeparableConv(channels)
        self.res_scale_raw = nn.Parameter(torch.tensor(math.log(math.exp(0.1) - 1.0)))

    def _entropy(self, logits):
        probs = torch.softmax(logits.float(), dim=1)
        entropy = -(probs * torch.log(torch.clamp(probs, min=1e-6))).sum(dim=1, keepdim=True)
        return entropy / math.log(float(self.num_classes))

    def forward(self, x, edge_logits, vegetation_prior):
        height, width = x.shape[-2:]
        coarse_logits = self.coarse_head(x)
        entropy = self._entropy(coarse_logits)

        edge_maps = [
            torch.sigmoid(
                F.interpolate(edge, size=(height, width), mode="bilinear", align_corners=False)
            )
            for edge in edge_logits
        ]
        boundary = torch.stack(edge_maps, dim=0).mean(dim=0).float()
        if vegetation_prior is None:
            prior = torch.zeros_like(boundary)
        else:
            prior = F.interpolate(
                vegetation_prior,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).float()

        guide = torch.cat([boundary, entropy, prior], dim=1)
        spatial_gate = torch.sigmoid(self.guide_proj(guide)).to(dtype=x.dtype)
        channel_gate = self.channel_gate(x)
        refined = self.refine(x)
        scale = F.softplus(self.res_scale_raw).to(dtype=x.dtype)
        return x + scale * refined * spatial_gate * channel_gate, coarse_logits, spatial_gate


class BoundaryConstrainedDecoder(nn.Module):
    def __init__(
        self,
        encoder_channels=(32, 64, 128, 192),
        num_classes=2,
        use_boundary_attention=True,
    ):
        super().__init__()
        c1, c2, c3, c4 = encoder_channels
        self.lateral4 = ConvBNAct(c4, 128, kernel_size=1, padding=0)
        self.fuse3 = BoundaryGatedFuse(128, c3, 96)
        self.fuse2 = BoundaryGatedFuse(96, c2, 64)
        self.fuse1 = BoundaryGatedFuse(64, c1, 48)
        self.boundary_attention = (
            BoundaryUncertaintyAttention(48, num_classes=num_classes)
            if use_boundary_attention
            else None
        )

        self.seg_head = nn.Sequential(
            ConvBNAct(48, 48, kernel_size=3),
            nn.Conv2d(48, num_classes, kernel_size=1),
        )
        self.boundary_head = nn.Sequential(
            ConvBNAct(48, 32, kernel_size=3),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, features, edge_logits, output_size, vegetation_prior=None):
        f1, f2, f3, f4 = features
        edge2, edge3, edge4 = edge_logits

        x = self.lateral4(f4)
        x = self.fuse3(x, f3, edge3)
        x = self.fuse2(x, f2, edge2)
        x = self.fuse1(x, f1, edge2)
        aux_seg_logits = None
        boundary_attention = None
        if self.boundary_attention is not None:
            x, aux_seg_logits, boundary_attention = self.boundary_attention(
                x,
                (edge2, edge3, edge4),
                vegetation_prior,
            )

        seg_logits = self.seg_head(x)
        boundary_logits = self.boundary_head(x)
        boundary_logits = boundary_logits + 0.2 * F.interpolate(
            edge2, size=boundary_logits.shape[-2:], mode="bilinear", align_corners=False
        )
        boundary_logits = boundary_logits + 0.2 * F.interpolate(
            edge3, size=boundary_logits.shape[-2:], mode="bilinear", align_corners=False
        )
        boundary_logits = boundary_logits + 0.2 * F.interpolate(
            edge4, size=boundary_logits.shape[-2:], mode="bilinear", align_corners=False
        )

        seg_logits = F.interpolate(
            seg_logits, size=output_size, mode="bilinear", align_corners=False
        )
        boundary_logits = F.interpolate(
            boundary_logits, size=output_size, mode="bilinear", align_corners=False
        )
        if aux_seg_logits is not None:
            aux_seg_logits = F.interpolate(
                aux_seg_logits, size=output_size, mode="bilinear", align_corners=False
            )
        return seg_logits, boundary_logits, aux_seg_logits, boundary_attention
