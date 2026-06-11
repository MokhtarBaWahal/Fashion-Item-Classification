"""Model architectures for classification, retrieval, and compression."""

from typing import Optional

import torch
from torch import nn


class StandardCNN(nn.Module):
    """Reference convolutional classifier backbone."""

    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: Optional[int] = None,
        input_channels: int = 1,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        output_dim = embedding_dim or num_classes
        self.head = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise 3x3 convolution followed by pointwise 1x1 channel mixing."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            # Depthwise: one filter per input channel
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1,
                      stride=stride, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            # Pointwise: mix channels with 1x1 conv
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeparableCNN(nn.Module):
    """Depthwise-separable classifier/retrieval backbone."""

    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: Optional[int] = None,
        input_channels: int = 1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 128, stride=2),
            DepthwiseSeparableBlock(128, 128, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        output_dim = embedding_dim or num_classes
        self.head = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


class CompactSeparableCNN(nn.Module):
    """Smaller depthwise-separable model used for distillation."""

    def __init__(
        self,
        num_classes: int = 10,
        embedding_dim: Optional[int] = None,
        input_channels: int = 1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.features = nn.Sequential(
            DepthwiseSeparableBlock(16, 32, stride=2),
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 64, stride=1),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        output_dim = embedding_dim or num_classes
        self.head = nn.Linear(64, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = x.flatten(1)
        return self.head(x)


def build_model(
    name: str,
    num_classes: int = 10,
    embedding_dim: Optional[int] = None,
    input_channels: int = 1,
) -> nn.Module:
    if name == "cnn":
        return StandardCNN(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            input_channels=input_channels,
        )
    if name == "separable_cnn":
        return SeparableCNN(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            input_channels=input_channels,
        )
    if name == "compact_separable_cnn":
        return CompactSeparableCNN(
            num_classes=num_classes,
            embedding_dim=embedding_dim,
            input_channels=input_channels,
        )
    raise ValueError(f"Unknown model: {name}")
