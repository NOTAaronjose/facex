"""Abstract face-detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.domain.detections import FaceDetection


class FaceDetector(ABC):
    """Abstract base class for face detectors."""

    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        camera_id: str = "",
    ) -> list[FaceDetection]:
        """Detect faces in one BGR uint8 frame."""

        raise NotImplementedError

    @abstractmethod
    def detect_batch(
        self,
        frames: list[np.ndarray],
        frame_numbers: list[int] | None = None,
        camera_id: str = "",
    ) -> list[list[FaceDetection]]:
        """Detect faces in a batch of frames."""

        raise NotImplementedError

    @abstractmethod
    def get_model_info(self) -> dict[str, str]:
        """Return model metadata."""

        raise NotImplementedError

    @abstractmethod
    def warm_up(self) -> None:
        """Run warm-up inference."""

        raise NotImplementedError
