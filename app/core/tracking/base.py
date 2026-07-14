"""Abstract face-tracker interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.domain.detections import FaceDetection
from app.domain.tracks import TrackedFace


class FaceTracker(ABC):
    """Abstract base class for multi-face trackers."""

    @abstractmethod
    def update(
        self,
        detections: list[FaceDetection],
        frame_number: int,
    ) -> list[TrackedFace]:
        """Update tracks with detections and return active tracked faces."""

        raise NotImplementedError

    @abstractmethod
    def get_active_tracks(self) -> list[TrackedFace]:
        """Return currently active tracks."""

        raise NotImplementedError

    @abstractmethod
    def get_lost_tracks(self) -> list[TrackedFace]:
        """Return recently lost tracks."""

        raise NotImplementedError
