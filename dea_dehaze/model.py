from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CentralDifferenceConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv.weight
        diff = weight.sum(dim=(2, 3), keepdim=True)
        center = torch.zeros_like(weight)
        center[:, :, 1:2, 1:2] = diff
        return F.conv2d(x, weight - center, self.conv.bias, padding=1)


class AngularDifferenceConv(nn.Module):
    def __init__(self, channels: int, theta: float = 1.0) -> None:
        super().__init__()
        self.theta = theta
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv.weight
        flat = weight.view(weight.shape[0], weight.shape[1], 9)
        perm = torch.tensor([3, 0, 1, 6, 4, 2, 7, 8, 5], device=flat.device)
        rotated = flat.index_select(dim=2, index=perm)
        mixed = (flat - self.theta * rotated).view_as(weight)
        return F.conv2d(x, mixed, self.conv.bias, padding=1)


class HorizontalDifferenceConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_1d = self.conv.weight
        kernel = torch.zeros(
            weight_1d.shape[0],
            weight_1d.shape[1],
            3,
            3,
            device=weight_1d.device,
            dtype=weight_1d.dtype,
        )
        kernel[:, :, :, 0] = weight_1d
        kernel[:, :, :, 2] = -weight_1d
        return F.conv2d(x, kernel, self.conv.bias, padding=1)


class VerticalDifferenceConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight_1d = self.conv.weight
        kernel = torch.zeros(
            weight_1d.shape[0],
            weight_1d.shape[1],
            3,
            3,
            device=weight_1d.device,
            dtype=weight_1d.dtype,
        )
        kernel[:, :, 0, :] = weight_1d
        kernel[:, :, 2, :] = -weight_1d
        return F.conv2d(x, kernel, self.conv.bias, padding=1)


class DEConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.cd = CentralDifferenceConv(channels)
        self.ad = AngularDifferenceConv(channels)
        self.hd = HorizontalDifferenceConv(channels)
        self.vd = VerticalDifferenceConv(channels)
        self.plain = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cd(x) + self.ad(x) + self.hd(x) + self.vd(x) + self.plain(x)
        return out / 5.0


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, padding_mode="reflect", bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_avg = x.mean(dim=1, keepdim=True)
        x_max, _ = x.max(dim=1, keepdim=True)
        return self.conv(torch.cat([x_avg, x_max], dim=1))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.pool(x))


class PixelAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            channels * 2,
            channels,
            kernel_size=7,
            padding=3,
            padding_mode="reflect",
            groups=channels,
            bias=True,
        )

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.conv(torch.cat([x, guide], dim=1)))


class ContentGuidedAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial = SpatialAttention()
        self.channel = ChannelAttention(channels)
        self.pixel = PixelAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spatial = self.spatial(x)
        channel = self.channel(x)
        guide = spatial + channel
        return x * self.pixel(x, guide)


class DEABlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = DEConv(channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.attn = ContentGuidedAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(x)
        residual = self.act(residual)
        residual = residual + x
        residual = self.conv2(residual)
        residual = self.attn(residual)
        return residual + x


class Downsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class FuseBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
            nn.GELU(),
            DEABlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DEANetLite(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 24,
        encoder_blocks: tuple[int, int] = (2, 2),
        bottleneck_blocks: int = 4,
        decoder_blocks: tuple[int, int] = (2, 2),
    ) -> None:
        super().__init__()

        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.enc1 = nn.Sequential(*[DEABlock(base_channels) for _ in range(encoder_blocks[0])])
        self.down1 = Downsample(base_channels)

        self.enc2 = nn.Sequential(*[DEABlock(base_channels * 2) for _ in range(encoder_blocks[1])])
        self.down2 = Downsample(base_channels * 2)

        self.bottleneck = nn.Sequential(*[DEABlock(base_channels * 4) for _ in range(bottleneck_blocks)])

        self.up2 = Upsample(base_channels * 4)
        self.fuse2 = FuseBlock(base_channels * 4, base_channels * 2)
        self.dec2 = nn.Sequential(*[DEABlock(base_channels * 2) for _ in range(decoder_blocks[0])])

        self.up1 = Upsample(base_channels * 2)
        self.fuse1 = FuseBlock(base_channels * 2, base_channels)
        self.dec1 = nn.Sequential(*[DEABlock(base_channels) for _ in range(decoder_blocks[1])])

        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual_input = x

        x0 = self.stem(x)
        x1 = self.enc1(x0)
        x2 = self.enc2(self.down1(x1))
        x3 = self.bottleneck(self.down2(x2))

        y2 = self.up2(x3)
        y2 = self.fuse2(torch.cat([y2, x2], dim=1))
        y2 = self.dec2(y2)

        y1 = self.up1(y2)
        y1 = self.fuse1(torch.cat([y1, x1], dim=1))
        y1 = self.dec1(y1)

        out = self.head(y1)
        return torch.clamp(out + residual_input, 0.0, 1.0)
