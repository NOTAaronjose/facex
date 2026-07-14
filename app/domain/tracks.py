"""Tracking domain models."""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.detections import AlignedFace, FaceDetection
from app.domain.embeddings import FaceEmbeddingResult
from app.domain.quality import FaceQualityResult


@dataclass
class TrackedFace:
    """A face being tracked across frames."""

    track_id: int
    detection: FaceDetection
    aligned_face: AlignedFace | None = None
    quality: FaceQualityResult | None = None
    embedding_result: FaceEmbeddingResult | None = None
    frames_tracked: int = 0
    frames_since_detection: int = 0
    is_confirmed: bool = False
