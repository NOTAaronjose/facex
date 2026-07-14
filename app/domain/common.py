"""Shared domain primitives."""

from __future__ import annotations

from enum import StrEnum


class ColourSpace(StrEnum):
    """Explicit image colour-space contract."""

    BGR = "BGR"
    RGB = "RGB"


class ModelFamily(StrEnum):
    """Supported recognition model families."""

    ADAFACE = "adaface"


class ImplementationFamily(StrEnum):
    """Supported model implementation families."""

    LEGACY_ADAFACE_PYTORCH = "legacy-adaface-pytorch"
