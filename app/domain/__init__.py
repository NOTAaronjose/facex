"""FaceX domain dataclasses and enums."""

from app.domain.detections import AlignedFace, AlignedFaceInput, FaceDetection, FacialLandmarks
from app.domain.embeddings import EmbeddingRecord, FaceEmbeddingResult
from app.domain.enrollment import EnrollmentResult, EnrollmentSample, PersonRecord
from app.domain.events import CameraRecord, RecognitionEvent, TrackingSession, UnknownSession
from app.domain.identities import (
    IdentityCandidate,
    IdentityMatch,
    IdentityStatus,
    TrackIdentityState,
)
from app.domain.quality import FaceQualityResult
from app.domain.tracks import TrackedFace

__all__ = [
    "AlignedFace",
    "AlignedFaceInput",
    "CameraRecord",
    "EmbeddingRecord",
    "EnrollmentResult",
    "EnrollmentSample",
    "FaceDetection",
    "FaceEmbeddingResult",
    "FaceQualityResult",
    "FacialLandmarks",
    "IdentityCandidate",
    "IdentityMatch",
    "IdentityStatus",
    "PersonRecord",
    "RecognitionEvent",
    "TrackIdentityState",
    "TrackedFace",
    "TrackingSession",
    "UnknownSession",
]
