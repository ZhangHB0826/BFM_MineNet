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


class NoiseAwareStem(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.low_branch = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)
        self.detail_branch = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)
        gate_channels = max(8, out_channels // 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, gate_channels, kernel_size=1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(gate_channels, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        smooth = F.avg_pool2d(x.float(), kernel_size=3, stride=1, padding=1)
        detail = x.float() - smooth
        low = self.low_branch(x)
        detail = self.detail_branch(detail.to(dtype=x.dtype))
        return low + detail * self.gate(low)


class NoiseAwareDownsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.low_refine = ConvBNAct(channels, channels, kernel_size=3, groups=channels)
        self.detail_down = ConvBNAct(
            channels,
            channels,
            kernel_size=3,
            stride=2,
            groups=channels,
        )
        gate_channels = max(8, channels // 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, gate_channels, kernel_size=1),
            nn.ReLU6(inplace=True),
            nn.Conv2d(gate_channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        smooth = F.avg_pool2d(x.float(), kernel_size=3, stride=1, padding=1)
        low = F.avg_pool2d(smooth, kernel_size=3, stride=2, padding=1)
        detail = x.float() - smooth
        low = self.low_refine(low.to(dtype=x.dtype))
        detail = self.detail_down(detail.to(dtype=x.dtype))
        return low + detail * self.gate(low)


class InvertedResidual(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        expansion=4,
        use_noise_aware_downsample=True,
    ):
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("InvertedResidual only supports stride 1 or 2.")
        hidden_channels = int(round(in_channels * expansion))
        self.use_residual = stride == 1 and in_channels == out_channels

        self.expand = ConvBNAct(in_channels, hidden_channels, kernel_size=1, padding=0)
        if stride == 2 and use_noise_aware_downsample:
            self.spatial = NoiseAwareDownsample(hidden_channels)
        else:
            self.spatial = ConvBNAct(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                stride=stride,
                groups=hidden_channels,
            )
        self.project = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        out = self.expand(x)
        out = self.spatial(out)
        out = self.project(out)
        if self.use_residual:
            out = out + x
        return out


class LightweightFeatureEncoder(nn.Module):
    def __init__(
        self,
        in_channels=5,
        widths=(32, 64, 128, 192),
        depths=(2, 2, 4, 2),
        use_noise_aware_downsample=True,
    ):
        super().__init__()
        if len(widths) != 4 or len(depths) != 4:
            raise ValueError("widths and depths must contain four stages.")

        self.out_channels = tuple(widths)
        if use_noise_aware_downsample:
            self.stem = NoiseAwareStem(in_channels, widths[0])
        else:
            self.stem = ConvBNAct(in_channels, widths[0], kernel_size=3, stride=2)
        self.stage1 = self._make_stage(
            widths[0],
            widths[0],
            depths[0],
            stride=1,
            expansion=2,
            use_noise_aware_downsample=use_noise_aware_downsample,
        )
        self.stage2 = self._make_stage(
            widths[0],
            widths[1],
            depths[1],
            stride=2,
            expansion=4,
            use_noise_aware_downsample=use_noise_aware_downsample,
        )
        self.stage3 = self._make_stage(
            widths[1],
            widths[2],
            depths[2],
            stride=2,
            expansion=4,
            use_noise_aware_downsample=use_noise_aware_downsample,
        )
        self.stage4 = self._make_stage(
            widths[2],
            widths[3],
            depths[3],
            stride=2,
            expansion=4,
            use_noise_aware_downsample=use_noise_aware_downsample,
        )

        self._init_weights()

    @staticmethod
    def _make_stage(in_channels, out_channels, depth, stride, expansion, use_noise_aware_downsample):
        blocks = [
            InvertedResidual(
                in_channels,
                out_channels,
                stride=stride,
                expansion=expansion,
                use_noise_aware_downsample=use_noise_aware_downsample,
            )
        ]
        for _ in range(1, depth):
            blocks.append(
                InvertedResidual(
                    out_channels,
                    out_channels,
                    stride=1,
                    expansion=expansion,
                    use_noise_aware_downsample=use_noise_aware_downsample,
                )
            )
        return nn.Sequential(*blocks)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f1, f2, f3, f4
