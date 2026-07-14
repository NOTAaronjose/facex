"""Legacy AdaFace preprocessing.

This module pins the Revision 1.1 contract: aligned 112x112 BGR uint8 input,
normalised as (pixel - 127.5) / 127.5, and converted to contiguous NCHW.
"""

from __future__ import annotations

import numpy as np

from app.domain.common import ColourSpace
from app.domain.detections import AlignedFaceInput
from app.errors import AdaFaceError


class AdaFacePreprocessor:
    """Legacy AdaFace preprocessing; do not duplicate elsewhere."""

    MEAN = 127.5
    STD = 127.5
    INPUT_SIZE = (112, 112)
    REQUIRED_COLOUR_SPACE = ColourSpace.BGR
    VERSION = "legacy-adaface-bgr-112-v2"

    def __init__(self, device: str = "cpu") -> None:
        self._device = device

    def preprocess_array(self, aligned_face: AlignedFaceInput) -> np.ndarray:
        """Return one contiguous NCHW float32 batch as a NumPy array."""

        self._validate_input(aligned_face)
        face = aligned_face.image.astype(np.float32)
        face = (face - self.MEAN) / self.STD
        return np.ascontiguousarray(face.transpose(2, 0, 1)[None, ...])

    def preprocess_batch_array(self, aligned_faces: list[AlignedFaceInput]) -> np.ndarray:
        """Return a contiguous NCHW float32 batch as a NumPy array."""

        if not aligned_faces:
            raise ValueError("Empty face list")
        arrays: list[np.ndarray] = []
        for aligned_face in aligned_faces:
            self._validate_input(aligned_face)
            face = aligned_face.image.astype(np.float32)
            face = (face - self.MEAN) / self.STD
            arrays.append(np.ascontiguousarray(face.transpose(2, 0, 1)))
        return np.ascontiguousarray(np.stack(arrays, axis=0))

    def preprocess_single(self, aligned_face: AlignedFaceInput) -> object:
        """Return one preprocessed torch tensor."""

        try:
            import torch
        except ImportError as exc:
            raise AdaFaceError(
                "FACEX-ADAFACE-003",
                "torch is required for AdaFace preprocessing tensors",
                retryable=False,
            ) from exc
        return torch.from_numpy(self.preprocess_array(aligned_face)).to(self._device)

    def preprocess_batch(self, aligned_faces: list[AlignedFaceInput]) -> object:
        """Return a preprocessed torch tensor batch."""

        try:
            import torch
        except ImportError as exc:
            raise AdaFaceError(
                "FACEX-ADAFACE-003",
                "torch is required for AdaFace preprocessing tensors",
                retryable=False,
            ) from exc
        return torch.from_numpy(self.preprocess_batch_array(aligned_faces)).to(self._device)

    def _validate_input(self, aligned_face: AlignedFaceInput) -> None:
        if aligned_face.colour_space is not self.REQUIRED_COLOUR_SPACE:
            raise ValueError(f"Expected BGR aligned face, got {aligned_face.colour_space}")
        if aligned_face.alignment_version == "":
            raise ValueError("alignment_version is required")
        face = aligned_face.image
        if not isinstance(face, np.ndarray):
            raise TypeError(f"Expected numpy array, got {type(face)}")
        if face.shape != (112, 112, 3):
            raise ValueError(f"Expected (112, 112, 3), got {face.shape}")
        if face.dtype != np.uint8:
            raise ValueError(f"Expected uint8, got {face.dtype}")
        if face.size == 0:
            raise ValueError("Empty face crop")
        if not np.all(np.isfinite(face)):
            raise ValueError("Non-finite values in face crop")
        if float(face.std()) < 1.0:
            raise ValueError("Near-uniform or blank face crop")
