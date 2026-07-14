"""Event, camera, frame, and session domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from app.domain.detections import AlignedFace, FaceDetection
from app.domain.embeddings import FaceEmbeddingResult
from app.domain.identities import IdentityMatch
from app.domain.quality import FaceQualityResult
from app.domain.tracks import TrackedFace
from app.utils.time import ensure_utc, utc_now


@dataclass
class RecognitionEvent:
    """A stored recognition event."""

    event_id: str = ""
    camera_id: str = ""
    person_id: str | None = None
    track_id: int = 0
    tracking_session_id: str | None = None
    unknown_session_id: str | None = None
    recognition_status: str = ""
    similarity_score: float = 0.0
    second_best_similarity: float | None = None
    ambiguity_margin: float | None = None
    quality_score: float = 0.0
    bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    first_seen_at: datetime | None = None
    last_seen_at: datetime | None = None
    snapshot_reference: str | None = None
    model_version: str = ""
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        self.first_seen_at = ensure_utc(self.first_seen_at)
        self.last_seen_at = ensure_utc(self.last_seen_at)
        self.created_at = ensure_utc(self.created_at) or utc_now()


@dataclass
class CameraRecord:
    """A registered camera."""

    camera_id: str = ""
    camera_name: str = ""
    camera_type: str = ""
    stream_url_encrypted: str = ""
    location_label: str = ""
    status: str = "inactive"
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_connected_at: datetime | None = None
    configuration: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.created_at = ensure_utc(self.created_at)
        self.updated_at = ensure_utc(self.updated_at)
        self.last_connected_at = ensure_utc(self.last_connected_at)


@dataclass
class TrackingSession:
    """Database record of a complete tracking session."""

    tracking_session_id: str = ""
    camera_id: str = ""
    track_id: int = 0
    person_id: str | None = None
    unknown_session_id: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    maximum_similarity: float = 0.0
    average_similarity: float = 0.0
    minimum_quality: float = 0.0
    maximum_quality: float = 0.0
    frame_count: int = 0
    identity_status: str = ""
    termination_reason: str = ""

    def __post_init__(self) -> None:
        self.started_at = ensure_utc(self.started_at)
        self.ended_at = ensure_utc(self.ended_at)


@dataclass
class UnknownSession:
    """A temporary identity session for an unrecognised person."""

    unknown_session_id: str = ""
    camera_id: str = ""
    temporary_embedding_reference: str | None = None
    representative_embedding: np.ndarray | None = field(default=None, repr=False)
    started_at: datetime | None = None
    last_seen_at: datetime | None = None
    expires_at: datetime | None = None
    storage_enabled: bool = False
    snapshot_path: str | None = None
    track_ids: list[int] = field(default_factory=list)
    frame_count: int = 0
    average_quality: float = 0.0
    deleted_at: datetime | None = None

    def __post_init__(self) -> None:
        self.started_at = ensure_utc(self.started_at)
        self.last_seen_at = ensure_utc(self.last_seen_at)
        self.expires_at = ensure_utc(self.expires_at)
        self.deleted_at = ensure_utc(self.deleted_at)

    @property
    def is_expired(self) -> bool:
        """Whether the unknown session has passed its TTL."""

        if self.expires_at is None:
            return False
        return utc_now() >= self.expires_at

    @property
    def is_deleted(self) -> bool:
        """Whether this session was deleted."""

        return self.deleted_at is not None


@dataclass
class RecentTrackEntry:
    """Recently lost or expired track stored in a re-identification cache."""

    track_id: int = 0
    person_id: str | None = None
    unknown_session_id: str | None = None
    representative_embedding: np.ndarray | None = field(default=None, repr=False)
    average_embedding: np.ndarray | None = field(default=None, repr=False)
    best_quality_embedding: np.ndarray | None = field(default=None, repr=False)
    last_seen_time: float = 0.0
    camera_id: str = ""
    last_bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    quality_score: float = 0.0
    model_version: str = ""
    preprocessing_version: str = ""
    alignment_version: str = ""
    feature_norm: float = 0.0
    frame_count: int = 0
    identity_status: str = ""


@dataclass
class FrameContext:
    """Per-frame processing context."""

    frame_number: int = 0
    timestamp: float = 0.0
    camera_id: str = ""
    frame: np.ndarray | None = field(default=None, repr=False)
    detections: list[FaceDetection] = field(default_factory=list)
    aligned_faces: list[AlignedFace] = field(default_factory=list)
    quality_results: list[FaceQualityResult] = field(default_factory=list)
    embeddings: list[FaceEmbeddingResult] = field(default_factory=list)
    tracked_faces: list[TrackedFace] = field(default_factory=list)
    identity_matches: list[IdentityMatch] = field(default_factory=list)
    recognition_events: list[RecognitionEvent] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Aggregated result from one frame's pipeline execution."""

    camera_id: str = ""
    frame_number: int = 0
    timestamp: float = 0.0
    detections: list[dict[str, object]] = field(default_factory=list)
    processing_time_ms: float = 0.0
    detection_time_ms: float = 0.0
    tracking_time_ms: float = 0.0
    alignment_time_ms: float = 0.0
    quality_time_ms: float = 0.0
    embedding_time_ms: float = 0.0
    matching_time_ms: float = 0.0
