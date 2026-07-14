from __future__ import annotations

import numpy as np
import pytest

from app.core.recognition.identity_matcher import (
    IdentityMatcher,
    InMemoryEmbeddingStore,
    MatchThresholds,
)
from app.core.recognition.similarity import l2_normalise
from app.core.temporal.identity_manager import TemporalConfig, TemporalIdentityManager
from app.core.tracking.bytetrack_tracker import ByteTrackConfig, ByteTrackFaceTracker
from app.domain.detections import FaceDetection
from app.domain.embeddings import EmbeddingRecord, FaceEmbeddingResult
from app.domain.identities import IdentityStatus
from app.domain.quality import FaceQualityResult


def _detection(x: int, confidence: float = 0.9) -> FaceDetection:
    return FaceDetection(
        bounding_box=(x, 10, x + 50, 70),
        confidence=confidence,
        landmarks=[
            (x + 15.0, 25.0),
            (x + 35.0, 25.0),
            (x + 25.0, 38.0),
            (x + 16.0, 55.0),
            (x + 34.0, 55.0),
        ],
    )


def _unit(index: int, epsilon_index: int | None = None, epsilon: float = 0.0) -> np.ndarray:
    vector = np.zeros(512, dtype=np.float32)
    vector[index] = 1.0
    if epsilon_index is not None:
        vector[epsilon_index] = epsilon
    return vector


def _embedding(vector: np.ndarray) -> FaceEmbeddingResult:
    return FaceEmbeddingResult(
        embedding=l2_normalise(vector),
        feature_norm=12.0,
        model_family="adaface",
        model_name="AdaFace IR-50",
        model_version="test-v1",
        checkpoint_identifier="adaface_ir50_ms1mv2",
        checkpoint_hash="a" * 64,
        embedding_dimension=512,
        preprocessing_version="legacy-adaface-bgr-112-v2",
        alignment_version="five-point-alignment-v1",
        is_valid=True,
    )


def _record(person_id: str, vector: np.ndarray, embedding_id: str) -> EmbeddingRecord:
    result = _embedding(vector)
    return EmbeddingRecord.from_result(
        result,
        person_id=person_id,
        embedding_id=embedding_id,
        quality_score=0.9,
    )


def _quality() -> FaceQualityResult:
    return FaceQualityResult(overall_score=0.9, suitable_for_recognition=True)


def test_bytetrack_keeps_track_id_across_adjacent_frames() -> None:
    tracker = ByteTrackFaceTracker(
        ByteTrackConfig(track_high_threshold=0.5, new_track_threshold=0.5, match_threshold=0.2)
    )

    first = tracker.update([_detection(10)], frame_number=1)
    second = tracker.update([_detection(12)], frame_number=2)

    assert len(first) == 1
    assert len(second) == 1
    assert first[0].track_id == second[0].track_id
    assert second[0].is_confirmed


def test_identity_matcher_requires_calibrated_thresholds() -> None:
    matcher = IdentityMatcher(InMemoryEmbeddingStore(), MatchThresholds())

    with pytest.raises(Exception, match="require calibration"):
        matcher.match(_embedding(_unit(0)), _quality())


def test_identity_matcher_returns_match_and_ambiguous() -> None:
    store = InMemoryEmbeddingStore()
    store.add(_record("PERSON-A", _unit(0), "A"), "Alice")
    matcher = IdentityMatcher(
        store,
        MatchThresholds(match_threshold=0.7, ambiguity_margin=0.05, minimum_face_quality=0.2),
    )

    match = matcher.match(_embedding(_unit(0)), _quality())

    assert match.decision == "MATCH"
    assert match.person_id == "PERSON-A"

    store.add(_record("PERSON-B", _unit(0, 1, 0.001), "B"), "Bob")
    ambiguous = matcher.match(_embedding(_unit(0)), _quality())

    assert ambiguous.decision == "AMBIGUOUS"


def test_temporal_confirmation_and_hysteresis() -> None:
    manager = TemporalIdentityManager(
        TemporalConfig(
            minimum_confirmation_frames=3,
            confirmation_window_frames=5,
            identity_replacement_min_frames=3,
            identity_replacement_similarity_threshold=0.8,
        )
    )
    match = _match("PERSON-A", 0.9)

    for frame in range(1, 4):
        state = manager.update(1, match, _quality(), frame, float(frame))

    assert state.identity_status == IdentityStatus.RECOGNIZED
    assert state.confirmed_person_id == "PERSON-A"

    ambiguous = _match(None, 0.0, decision="AMBIGUOUS")
    retained = manager.update(1, ambiguous, _quality(), 4, 4.0)

    assert retained.identity_status == IdentityStatus.RECOGNIZED
    assert retained.confirmed_person_id == "PERSON-A"

    for frame in range(5, 8):
        retained = manager.update(1, _match("PERSON-B", 0.9), _quality(), frame, float(frame))

    assert retained.identity_status == IdentityStatus.RECOGNIZED
    assert retained.confirmed_person_id == "PERSON-B"


def _match(person_id: str | None, similarity: float, decision: str = "MATCH") -> object:
    from app.domain.identities import IdentityMatch

    return IdentityMatch(
        person_id=person_id,
        best_similarity=similarity,
        decision=decision,
        quality_score=0.9,
    )
