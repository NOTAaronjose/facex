"""Identity matching and temporal state domain models."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


class IdentityStatus(StrEnum):
    """Temporal identity states."""

    DETECTED = "DETECTED"
    TRACKING = "TRACKING"
    UNRESOLVED = "UNRESOLVED"
    INSUFFICIENT_QUALITY = "INSUFFICIENT_QUALITY"
    IDENTITY_CANDIDATE = "IDENTITY_CANDIDATE"
    RECOGNIZED = "RECOGNIZED"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"
    LOST = "LOST"
    EXPIRED = "EXPIRED"


class IdentityDecision(StrEnum):
    """Per-frame identity-match decision."""

    MATCH = "MATCH"
    AMBIGUOUS = "AMBIGUOUS"
    BELOW_THRESHOLD = "BELOW_THRESHOLD"
    INSUFFICIENT_QUALITY = "INSUFFICIENT_QUALITY"
    MODEL_VERSION_MISMATCH = "MODEL_VERSION_MISMATCH"
    INVALID_EMBEDDING = "INVALID_EMBEDDING"
    NO_CANDIDATES = "NO_CANDIDATES"
    UNKNOWN = "UNKNOWN"


@dataclass
class IdentityCandidate:
    """A candidate identity match for a detected face."""

    person_id: str
    display_name: str | None
    similarity: float
    matched_embedding_id: str
    template_quality: float
    rank: int


@dataclass
class IdentityMatch:
    """The result of identity matching for one face."""

    person_id: str | None = None
    display_name: str | None = None
    best_similarity: float = 0.0
    second_best_similarity: float | None = None
    ambiguity_margin: float | None = None
    matched_embedding_id: str | None = None
    quality_score: float = 0.0
    decision: str = IdentityDecision.UNKNOWN.value
    reason: str | None = None
    candidates: list[IdentityCandidate] | None = None

    @property
    def is_recognised(self) -> bool:
        """Whether the frame-level matcher produced a positive match."""

        return self.decision == IdentityDecision.MATCH.value


@dataclass
class TrackIdentityState:
    """Bounded temporal identity state for one track."""

    track_id: int
    candidate_person_id: str | None = None
    confirmed_person_id: str | None = None
    accepted_embeddings: deque[np.ndarray] = field(default_factory=deque, repr=False)
    similarity_history: deque[float] = field(default_factory=deque)
    quality_history: deque[float] = field(default_factory=deque)
    feature_norm_history: deque[float] = field(default_factory=deque)
    candidate_history: deque[str | None] = field(default_factory=deque)
    matching_frame_count: int = 0
    conflicting_frame_count: int = 0
    insufficient_quality_frame_count: int = 0
    first_seen_frame: int = 0
    last_processed_frame: int = 0
    last_seen_timestamp: float = 0.0
    identity_status: IdentityStatus = IdentityStatus.DETECTED
    confirmation_streak: int = 0
    frames_since_last_recognition: int = 0
    replacement_candidate_id: str | None = None
    replacement_candidate_streak: int = 0
    replacement_similarity_history: deque[float] = field(default_factory=deque)

    @property
    def is_confirmed(self) -> bool:
        """Whether a permanent identity is confirmed for this track."""

        return self.identity_status == IdentityStatus.RECOGNIZED

    @property
    def weighted_similarity(self) -> float | None:
        """Quality-weighted mean similarity across the bounded evidence window."""

        if not self.similarity_history:
            return None
        if len(self.similarity_history) != len(self.quality_history):
            return sum(self.similarity_history) / len(self.similarity_history)
        total_weight = sum(self.quality_history)
        if total_weight <= 0:
            return sum(self.similarity_history) / len(self.similarity_history)
        return sum(
            similarity * quality
            for similarity, quality in zip(
                self.similarity_history,
                self.quality_history,
                strict=True,
            )
        ) / total_weight
