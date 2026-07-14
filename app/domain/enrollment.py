"""Enrollment domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from app.utils.time import ensure_utc


class PersonStatus(StrEnum):
    """Enrollment person lifecycle status."""

    ACTIVE = "active"
    DISABLED = "disabled"
    DELETED = "deleted"


class ConsentStatus(StrEnum):
    """Consent lifecycle status."""

    GRANTED = "granted"
    WITHDRAWN = "withdrawn"
    PENDING = "pending"


@dataclass
class PersonRecord:
    """A person enrolled in the FaceX system."""

    person_id: str = ""
    display_name: str = ""
    external_reference: str | None = None
    status: PersonStatus = PersonStatus.ACTIVE
    notes: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    disabled_at: datetime | None = None
    deleted_at: datetime | None = None
    consent_status: ConsentStatus = ConsentStatus.PENDING
    consent_recorded_at: datetime | None = None
    consent_withdrawn_at: datetime | None = None
    retention_policy_id: str | None = None
    created_by: str | None = None
    updated_by: str | None = None
    embedding_count: int = 0
    active_embedding_count: int = 0

    def __post_init__(self) -> None:
        self.created_at = ensure_utc(self.created_at)
        self.updated_at = ensure_utc(self.updated_at)
        self.disabled_at = ensure_utc(self.disabled_at)
        self.deleted_at = ensure_utc(self.deleted_at)
        self.consent_recorded_at = ensure_utc(self.consent_recorded_at)
        self.consent_withdrawn_at = ensure_utc(self.consent_withdrawn_at)


class SampleRejectionReason(StrEnum):
    """Reasons an enrollment image can be rejected."""

    NO_FACE = "no_face_detected"
    MULTIPLE_FACES = "multiple_faces_detected"
    LOW_QUALITY = "quality_below_threshold"
    BLUR = "excessive_blur"
    DARK = "underexposed"
    BRIGHT = "overexposed"
    EXTREME_POSE = "extreme_pose_angle"
    ALIGNMENT_FAILED = "alignment_failed"
    EMBEDDING_FAILED = "embedding_generation_failed"
    OUTLIER = "outlier_detected"
    IDENTITY_MISMATCH = "identity_inconsistency"


@dataclass
class EnrollmentSample:
    """One image sample in an enrollment session."""

    sample_id: str = ""
    enrollment_session_id: str = ""
    embedding_id: str | None = None
    quality_score: float = 0.0
    rejection_reason: SampleRejectionReason | None = None
    pose_label: str | None = None
    source_reference: str | None = None
    created_at: datetime | None = None
    is_accepted: bool = False

    def __post_init__(self) -> None:
        self.created_at = ensure_utc(self.created_at)

    @property
    def is_rejected(self) -> bool:
        """Whether this sample was rejected."""

        return self.rejection_reason is not None


class EnrollmentStatus(StrEnum):
    """Enrollment session status."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class EnrollmentResult:
    """Result of a complete enrollment session."""

    enrollment_session_id: str = ""
    person_id: str = ""
    status: EnrollmentStatus = EnrollmentStatus.IN_PROGRESS
    started_at: datetime | None = None
    completed_at: datetime | None = None
    total_samples: int = 0
    accepted_samples: int = 0
    rejected_samples: int = 0
    samples: list[EnrollmentSample] = field(default_factory=list)
    centroid_embedding_id: str | None = None
    representative_embedding_ids: list[str] = field(default_factory=list)
    average_pairwise_similarity: float = 0.0
    minimum_pairwise_similarity: float = 0.0
    outlier_count: int = 0
    consent_reference: str | None = None
    created_by: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        self.started_at = ensure_utc(self.started_at)
        self.completed_at = ensure_utc(self.completed_at)
