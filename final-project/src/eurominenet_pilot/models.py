"""Proposal-defined Siamese and early-fusion ResNet-18 U-Nets."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

SENTINEL2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")


def sentinel2_input_weight(rgb_weight: Tensor) -> Tensor:
    """Expand ImageNet RGB filters to the proposal's ordered 10 Sentinel-2 bands.

    ImageNet channels are RGB. EuroMineNet is B2, B3, B4, ..., so B4 receives the red
    filter, B3 the green filter, B2 the blue filter, and every remaining band receives
    the mean RGB filter as predeclared in the proposal.
    """
    if rgb_weight.ndim != 4 or rgb_weight.shape[1] != 3:
        raise ValueError("expected convolution weights shaped (out_channels, 3, height, width)")
    expanded = rgb_weight.mean(dim=1, keepdim=True).repeat(1, len(SENTINEL2_BANDS), 1, 1)
    expanded[:, 0] = rgb_weight[:, 2]  # B2 <- blue
    expanded[:, 1] = rgb_weight[:, 1]  # B3 <- green
    expanded[:, 2] = rgb_weight[:, 0]  # B4 <- red
    return expanded


def early_fusion_input_weight(rgb_weight: Tensor) -> Tensor:
    """Create symmetric earlier/later initialization for the 20-channel baseline.

    Each temporal half receives the same 10-band mapping. Dividing both halves by two
    preserves the 10-band convolution response when the earlier and later inputs match.
    """
    ten_band = sentinel2_input_weight(rgb_weight)
    return torch.cat((ten_band, ten_band), dim=1) * 0.5


class ResNet18Encoder(nn.Module):
    """ResNet-18 feature pyramid with a proposal-compatible input convolution."""

    channels = (64, 64, 128, 256, 512)

    def __init__(self, input_channels: int, *, pretrained: bool = True) -> None:
        super().__init__()
        if input_channels not in (10, 11, 12, 20, 22, 24):
            raise ValueError("ResNet18Encoder expects 10–12 or 20–24 even fusion channels")
        fusion = input_channels >= 20
        base_channels = 20 if fusion else 10
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        rgb_weight = backbone.conv1.weight.detach().clone()
        backbone.conv1 = nn.Conv2d(
            base_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        with torch.no_grad():
            if fusion:
                backbone.conv1.weight.copy_(early_fusion_input_weight(rgb_weight))
            else:
                backbone.conv1.weight.copy_(sentinel2_input_weight(rgb_weight))
            if input_channels != base_channels:
                # Match the optical baseline at initialization and keep downstream RNG identical.
                with torch.random.fork_rng(devices=[]):
                    expanded = nn.Conv2d(input_channels, 64, 7, stride=2, padding=3, bias=False)
                expanded.weight.zero_()
                expanded.weight[:, :10].copy_(backbone.conv1.weight[:, :10])
                if fusion:
                    later = input_channels // 2
                    expanded.weight[:, later:later + 10].copy_(backbone.conv1.weight[:, 10:])
                backbone.conv1 = expanded

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, image: Tensor) -> tuple[Tensor, ...]:
        stem = self.relu(self.bn1(self.conv1(image)))
        layer1 = self.layer1(self.maxpool(stem))
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)
        return stem, layer1, layer2, layer3, layer4


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Sequential):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(output_channels), output_channels),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    def __init__(self, input_channels: int, skip_channels: int, output_channels: int) -> None:
        super().__init__()
        self.block = ConvBlock(input_channels + skip_channels, output_channels)

    def forward(self, current: Tensor, skip: Tensor) -> Tensor:
        current = F.interpolate(current, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((current, skip), dim=1))


class UNetDecoder(nn.Module):
    """Common decoder topology used by both proposal models."""

    def __init__(self, encoder_channels: Sequence[int]) -> None:
        super().__init__()
        if len(encoder_channels) != 5:
            raise ValueError("decoder expects five encoder scales")
        stem, layer1, layer2, layer3, layer4 = encoder_channels
        self.bridge = ConvBlock(layer4, 512)
        self.up3 = UpBlock(512, layer3, 256)
        self.up2 = UpBlock(256, layer2, 128)
        self.up1 = UpBlock(128, layer1, 64)
        self.up0 = UpBlock(64, stem, 64)
        self.full_resolution = ConvBlock(64, 32)
        self.classifier = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, features: Sequence[Tensor], output_size: tuple[int, int]) -> Tensor:
        stem, layer1, layer2, layer3, layer4 = features
        current = self.bridge(layer4)
        current = self.up3(current, layer3)
        current = self.up2(current, layer2)
        current = self.up1(current, layer1)
        current = self.up0(current, stem)
        current = F.interpolate(current, size=output_size, mode="bilinear", align_corners=False)
        return self.classifier(self.full_resolution(current))


class SiameseUNet(nn.Module):
    """Shared-weight bitemporal encoder with ordered multiscale concatenation."""

    def __init__(self, *, pretrained: bool = True, bands: int = 10) -> None:
        super().__init__()
        if bands not in (10, 11, 12):
            raise ValueError("Siamese U-Net expects 10–12 channels per date")
        self.encoder = ResNet18Encoder(bands, pretrained=pretrained)
        self.decoder = UNetDecoder(tuple(channel * 2 for channel in self.encoder.channels))

    def forward(self, earlier: Tensor, later: Tensor) -> Tensor:
        if earlier.shape != later.shape:
            raise ValueError("earlier and later tensors must have identical shapes")
        earlier_features = self.encoder(earlier)
        later_features = self.encoder(later)
        ordered_features = tuple(
            torch.cat((earlier_feature, later_feature), dim=1)
            for earlier_feature, later_feature in zip(earlier_features, later_features, strict=True)
        )
        return self.decoder(ordered_features, earlier.shape[-2:])


class EarlyFusionUNet(nn.Module):
    """Matched U-Net baseline using ordered [earlier, later] input stacking."""

    def __init__(self, *, pretrained: bool = True, bands: int = 10) -> None:
        super().__init__()
        if bands not in (10, 11, 12):
            raise ValueError("Early-fusion U-Net expects 10–12 channels per date")
        self.encoder = ResNet18Encoder(2 * bands, pretrained=pretrained)
        self.decoder = UNetDecoder(self.encoder.channels)

    def forward(self, earlier: Tensor, later: Tensor) -> Tensor:
        if earlier.shape != later.shape:
            raise ValueError("earlier and later tensors must have identical shapes")
        features = self.encoder(torch.cat((earlier, later), dim=1))
        return self.decoder(features, earlier.shape[-2:])


def build_model(name: str, *, pretrained: bool = True, bands: int = 10) -> nn.Module:
    if name == "siamese":
        return SiameseUNet(pretrained=pretrained, bands=bands)
    if name == "early_fusion":
        return EarlyFusionUNet(pretrained=pretrained, bands=bands)
    raise ValueError(f"unsupported model: {name}")


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
