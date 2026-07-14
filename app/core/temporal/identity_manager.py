"""Bounded temporal identity confirmation and hysteresis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from app.domain.identities import IdentityMatch, IdentityStatus, TrackIdentityState
from app.domain.quality import FaceQualityResult


@dataclass(frozen=True)
class TemporalConfig:
    """Temporal identity configuration."""

    confirmation_window_frames: int = 10
    minimum_confirmation_frames: int = 3
    maximum_conflicting_frames: int = 5
    identity_replacement_min_frames: int = 3
    identity_replacement_similarity_threshold: float | None = None
    recognition_cooldown_frames: int = 10

    def __post_init__(self) -> None:
        if self.confirmation_window_frames < self.minimum_confirmation_frames:
            raise ValueError("confirmation_window_frames must be >= minimum_confirmation_frames")
        if self.minimum_confirmation_frames <= 0:
            raise ValueError("minimum_confirmation_frames must be positive")


class TemporalIdentityManager:
    """Manage identity state across multiple observations."""

    def __init__(self, config: TemporalConfig) -> None:
        if config.identity_replacement_similarity_threshold is None:
            raise ValueError(
                "IDENTITY_REPLACEMENT_SIMILARITY_THRESHOLD must be calibrated "
                "before temporal recognition is enabled"
            )
        self._config = config
        self._track_states: dict[int, TrackIdentityState] = {}

    def update(
        self,
        track_id: int,
        match_result: IdentityMatch,
        quality: FaceQualityResult,
        frame_number: int,
        timestamp: float,
        query_embedding: np.ndarray | None = None,
    ) -> TrackIdentityState:
        """Update one track with a frame-level identity match."""

        state = self._get_or_create_state(track_id, frame_number, timestamp)
        state.last_processed_frame = frame_number
        state.last_seen_timestamp = timestamp
        if not quality.suitable_for_recognition:
            state.insufficient_quality_frame_count += 1
            if not state.is_confirmed:
                state.identity_status = IdentityStatus.INSUFFICIENT_QUALITY
            return state
        if match_result.decision == "MATCH" and match_result.person_id is not None:
            return self._record_match(state, match_result, quality, query_embedding)
        if match_result.decision == "AMBIGUOUS":
            state.candidate_history.append(None)
            if not state.is_confirmed:
                state.identity_status = IdentityStatus.AMBIGUOUS
            return state
        if match_result.decision in {"BELOW_THRESHOLD", "NO_CANDIDATES", "UNKNOWN"}:
            state.candidate_history.append(None)
            if state.is_confirmed:
                return state
            no_match_votes = sum(1 for item in state.candidate_history if item is None)
            if no_match_votes >= self._config.minimum_confirmation_frames:
                state.identity_status = IdentityStatus.UNKNOWN
            else:
                state.identity_status = IdentityStatus.UNRESOLVED
            return state
        return state

    def mark_lost(self, track_id: int) -> TrackIdentityState | None:
        """Mark a track as lost."""

        state = self._track_states.get(track_id)
        if state is not None:
            state.identity_status = IdentityStatus.LOST
        return state

    def mark_expired(self, track_id: int) -> TrackIdentityState | None:
        """Mark a track as expired."""

        state = self._track_states.get(track_id)
        if state is not None:
            state.identity_status = IdentityStatus.EXPIRED
        return state

    def get_state(self, track_id: int) -> TrackIdentityState | None:
        """Return a track identity state."""

        return self._track_states.get(track_id)

    def should_attempt_recognition(self, track_id: int) -> bool:
        """Apply recognition cooldown for confirmed identities."""

        state = self._track_states.get(track_id)
        if state is None or not state.is_confirmed:
            return True
        return state.frames_since_last_recognition >= self._config.recognition_cooldown_frames

    def _record_match(
        self,
        state: TrackIdentityState,
        match_result: IdentityMatch,
        quality: FaceQualityResult,
        query_embedding: np.ndarray | None,
    ) -> TrackIdentityState:
        candidate_id = match_result.person_id
        assert candidate_id is not None
        state.candidate_history.append(candidate_id)
        state.similarity_history.append(match_result.best_similarity)
        state.quality_history.append(quality.overall_score)
        if quality.adaface_feature_norm is not None:
            state.feature_norm_history.append(quality.adaface_feature_norm)
        if query_embedding is not None:
            state.accepted_embeddings.append(query_embedding.copy())
        if state.is_confirmed:
            if candidate_id == state.confirmed_person_id:
                self._reinforce_confirmed_identity(state, candidate_id)
            else:
                self._record_replacement_evidence(state, candidate_id, match_result.best_similarity)
            return state
        if state.candidate_person_id != candidate_id:
            state.candidate_person_id = candidate_id
            state.matching_frame_count = 1
            state.confirmation_streak = 1
            state.conflicting_frame_count = 0
        else:
            state.matching_frame_count += 1
            state.confirmation_streak += 1
        state.identity_status = IdentityStatus.IDENTITY_CANDIDATE
        consistent_votes = sum(1 for item in state.candidate_history if item == candidate_id)
        if (
            consistent_votes >= self._config.minimum_confirmation_frames
            and state.confirmation_streak >= self._config.minimum_confirmation_frames
        ):
            state.confirmed_person_id = candidate_id
            state.identity_status = IdentityStatus.RECOGNIZED
            state.frames_since_last_recognition = 0
            self._reset_replacement_evidence(state)
        return state

    def _create_state(
        self,
        track_id: int,
        frame_number: int,
        timestamp: float,
    ) -> TrackIdentityState:
        window = self._config.confirmation_window_frames
        return TrackIdentityState(
            track_id=track_id,
            accepted_embeddings=deque(maxlen=window),
            similarity_history=deque(maxlen=window),
            quality_history=deque(maxlen=window),
            feature_norm_history=deque(maxlen=window),
            candidate_history=deque(maxlen=window),
            replacement_similarity_history=deque(
                maxlen=self._config.identity_replacement_min_frames
            ),
            first_seen_frame=frame_number,
            last_processed_frame=frame_number,
            last_seen_timestamp=timestamp,
        )

    def _get_or_create_state(
        self,
        track_id: int,
        frame_number: int,
        timestamp: float,
    ) -> TrackIdentityState:
        state = self._track_states.get(track_id)
        if state is None:
            state = self._create_state(track_id, frame_number, timestamp)
            self._track_states[track_id] = state
        return state

    def _reinforce_confirmed_identity(self, state: TrackIdentityState, candidate_id: str) -> None:
        state.candidate_person_id = candidate_id
        state.matching_frame_count += 1
        state.confirmation_streak += 1
        state.conflicting_frame_count = 0
        state.frames_since_last_recognition = 0
        state.identity_status = IdentityStatus.RECOGNIZED
        self._reset_replacement_evidence(state)

    def _record_replacement_evidence(
        self,
        state: TrackIdentityState,
        candidate_id: str,
        similarity: float,
    ) -> None:
        if state.replacement_candidate_id != candidate_id:
            state.replacement_candidate_id = candidate_id
            state.replacement_candidate_streak = 0
            state.replacement_similarity_history.clear()
        state.replacement_candidate_streak += 1
        state.replacement_similarity_history.append(similarity)
        state.conflicting_frame_count += 1
        required_frames = self._config.identity_replacement_min_frames
        required_similarity = self._config.identity_replacement_similarity_threshold
        assert required_similarity is not None
        mean_replacement_similarity = (
            sum(state.replacement_similarity_history) / len(state.replacement_similarity_history)
        )
        if (
            state.replacement_candidate_streak >= required_frames
            and mean_replacement_similarity >= required_similarity
        ):
            state.confirmed_person_id = candidate_id
            state.candidate_person_id = candidate_id
            state.identity_status = IdentityStatus.RECOGNIZED
            state.matching_frame_count = state.replacement_candidate_streak
            state.frames_since_last_recognition = 0
            self._reset_replacement_evidence(state)

    @staticmethod
    def _reset_replacement_evidence(state: TrackIdentityState) -> None:
        state.replacement_candidate_id = None
        state.replacement_candidate_streak = 0
        state.replacement_similarity_history.clear()
