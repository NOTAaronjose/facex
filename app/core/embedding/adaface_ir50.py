"""Legacy AdaFace IR-50 backbone definition.

The checkpoint used by FaceX follows the official AdaFace PyTorch module
layout: input_layer, body and output_layer. This module is imported lazily so
the rest of the application can load without PyTorch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn


class Flatten(nn.Module):
    """Flatten a tensor while preserving the batch dimension."""

    def forward(self, value: Tensor) -> Tensor:
        """Return a flattened tensor."""

        return value.view(value.size(0), -1)


class BasicBlockIR(nn.Module):
    """Residual IR block used by the legacy AdaFace backbone."""

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer: nn.Module = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(depth),
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(depth),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(depth),
        )

    def forward(self, value: Tensor) -> Tensor:
        """Run the residual block."""

        return self.res_layer(value) + self.shortcut_layer(value)


@dataclass(frozen=True)
class Bottleneck:
    """One legacy AdaFace IR block specification."""

    in_channel: int
    depth: int
    stride: int


def _block_group(
    in_channel: int,
    depth: int,
    num_units: int,
    stride: int = 2,
) -> list[Bottleneck]:
    return [Bottleneck(in_channel, depth, stride)] + [
        Bottleneck(depth, depth, 1) for _ in range(num_units - 1)
    ]


def _ir_blocks(num_layers: int) -> list[list[Bottleneck]]:
    if num_layers == 50:
        return [
            _block_group(64, 64, 3),
            _block_group(64, 128, 4),
            _block_group(128, 256, 14),
            _block_group(256, 512, 3),
        ]
    raise ValueError(f"Unsupported AdaFace IR depth: {num_layers}")


class AdaFaceIRBackbone(nn.Module):
    """Official-layout AdaFace IR backbone returning feature and feature norm."""

    def __init__(
        self,
        input_size: tuple[int, int] = (112, 112),
        num_layers: int = 50,
        embedding_size: int = 512,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        if input_size not in {(112, 112), (224, 224)}:
            raise ValueError("AdaFace input_size must be (112, 112) or (224, 224)")
        output_channel = 512
        spatial_size = 7 if input_size == (112, 112) else 14
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(output_channel),
            nn.Dropout(dropout),
            Flatten(),
            nn.Linear(output_channel * spatial_size * spatial_size, embedding_size),
            nn.BatchNorm1d(embedding_size, affine=False),
        )
        modules: list[nn.Module] = []
        for group in _ir_blocks(num_layers):
            for spec in group:
                modules.append(BasicBlockIR(spec.in_channel, spec.depth, spec.stride))
        self.body = nn.Sequential(*modules)

    def forward(self, value: Tensor) -> tuple[Tensor, Tensor]:
        """Return the model feature and the model-provided feature norm."""

        value = self.input_layer(value)
        value = self.body(value)
        feature = self.output_layer(value)
        feature_norm = torch.norm(feature, 2, 1, keepdim=True)
        normalised_feature = torch.div(feature, feature_norm)
        return normalised_feature, feature_norm


def ir50(num_features: int = 512) -> AdaFaceIRBackbone:
    """Create the legacy AdaFace IR-50 backbone."""

    return AdaFaceIRBackbone(num_layers=50, embedding_size=num_features)


BACKBONES: dict[str, Callable[..., AdaFaceIRBackbone]] = {
    "ir50": ir50,
}
