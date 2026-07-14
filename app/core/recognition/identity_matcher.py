"""Cosine-similarity identity matcher."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from app.core.embedding.embedding_validator import EmbeddingValidator
from app.core.recognition.similarity import cosine_similarity
from app.domain.embeddings import EmbeddingRecord, FaceEmbeddingResult
from app.domain.identities import IdentityCandidate, IdentityDecision, IdentityMatch
from app.domain.quality import FaceQualityResult
from app.errors import RecognitionError


@dataclass(frozen=True)
class MatchThresholds:
    """Calibrated recognition thresholds."""

    match_threshold: float | None = None
    rejection_threshold: float | None = None
    ambiguity_margin: float | None = None
    minimum_face_quality: float | None = None
    top_k: int = 10

    def require_calibrated(self) -> None:
        """Require thresholds needed for match decisions."""

        missing = [
            name
            for name, value in {
                "match_threshold": self.match_threshold,
                "ambiguity_margin": self.ambiguity_margin,
                "minimum_face_quality": self.minimum_face_quality,
            }.items()
            if value is None
        ]
        if missing:
            raise RecognitionError(
                "FACEX-RECOGNITION-002",
                f"Recognition thresholds require calibration: {', '.join(missing)}",
                retryable=False,
            )


@dataclass
class InMemoryEmbeddingStore:
    """Local Phase 1 embedding store used by image enrollment/recognition."""

    records: list[EmbeddingRecord] = field(default_factory=list)
    display_names: dict[str, str] = field(default_factory=dict)

    def add(self, record: EmbeddingRecord, display_name: str | None = None) -> None:
        """Add one embedding record."""

        self.records.append(record)
        if display_name is not None:
            self.display_names[record.person_id] = display_name

    def extend(self, records: Iterable[EmbeddingRecord], display_name: str | None = None) -> None:
        """Add multiple embedding records."""

        for record in records:
            self.add(record, display_name=display_name)

    def compatible_records(self, embedding: FaceEmbeddingResult) -> list[EmbeddingRecord]:
        """Return active records compatible with a query embedding."""

        return [
            record
            for record in self.records
            if record.is_active
            and record.embedding_vector is not None
            and record.model_family == embedding.model_family
            and record.model_version == embedding.model_version
            and record.checkpoint_identifier == embedding.checkpoint_identifier
            and record.embedding_dimension == embedding.embedding_dimension
            and record.preprocessing_version == embedding.preprocessing_version
            and record.alignment_version == embedding.alignment_version
        ]


class IdentityMatcher:
    """Match one valid embedding against local compatible embeddings."""

    def __init__(
        self,
        store: InMemoryEmbeddingStore,
        thresholds: MatchThresholds,
        validator: EmbeddingValidator | None = None,
    ) -> None:
        self._store = store
        self._thresholds = thresholds
        self._validator = validator or EmbeddingValidator()

    def match(
        self,
        embedding: FaceEmbeddingResult,
        quality: FaceQualityResult,
    ) -> IdentityMatch:
        """Return a thresholded identity match result."""

        validation = self._validator.validate(embedding)
        if not validation.is_valid:
            return IdentityMatch(
                decision=IdentityDecision.INVALID_EMBEDDING.value,
                quality_score=quality.overall_score,
                reason="; ".join(validation.errors),
            )
        self._thresholds.require_calibrated()
        assert self._thresholds.minimum_face_quality is not None
        if (
            not quality.suitable_for_recognition
            or quality.overall_score < self._thresholds.minimum_face_quality
        ):
            return IdentityMatch(
                decision=IdentityDecision.INSUFFICIENT_QUALITY.value,
                quality_score=quality.overall_score,
                reason="Quality below calibrated minimum",
            )
        compatible = self._store.compatible_records(embedding)
        if not compatible:
            if self._store.records:
                decision = IdentityDecision.MODEL_VERSION_MISMATCH.value
                no_candidate_reason = "No compatible active embeddings"
            else:
                decision = IdentityDecision.NO_CANDIDATES.value
                no_candidate_reason = "No enrolled embeddings"
            return IdentityMatch(
                decision=decision,
                quality_score=quality.overall_score,
                reason=no_candidate_reason,
            )
        candidates = self._rank_candidates(embedding, compatible)
        best = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None
        margin = None if second is None else best.similarity - second.similarity
        assert self._thresholds.match_threshold is not None
        assert self._thresholds.ambiguity_margin is not None
        match_reason: str | None
        if best.similarity < self._thresholds.match_threshold:
            decision = IdentityDecision.BELOW_THRESHOLD.value
            match_reason = "Best similarity below calibrated match threshold"
        elif (
            second is not None
            and margin is not None
            and margin < self._thresholds.ambiguity_margin
        ):
            decision = IdentityDecision.AMBIGUOUS.value
            match_reason = "Top candidates are within calibrated ambiguity margin"
        else:
            decision = IdentityDecision.MATCH.value
            match_reason = None
        return IdentityMatch(
            person_id=best.person_id if decision == IdentityDecision.MATCH.value else None,
            display_name=best.display_name if decision == IdentityDecision.MATCH.value else None,
            best_similarity=best.similarity,
            second_best_similarity=second.similarity if second else None,
            ambiguity_margin=margin,
            matched_embedding_id=best.matched_embedding_id,
            quality_score=quality.overall_score,
            decision=decision,
            reason=match_reason,
            candidates=candidates[: self._thresholds.top_k],
        )

    def _rank_candidates(
        self,
        embedding: FaceEmbeddingResult,
        records: list[EmbeddingRecord],
    ) -> list[IdentityCandidate]:
        grouped: dict[str, list[tuple[float, EmbeddingRecord]]] = {}
        for record in records:
            assert record.embedding_vector is not None
            similarity = cosine_similarity(embedding.embedding, record.embedding_vector)
            grouped.setdefault(record.person_id, []).append((similarity, record))
        person_candidates: list[IdentityCandidate] = []
        for person_id, scored_records in grouped.items():
            scored_records.sort(key=lambda item: item[0], reverse=True)
            top_records = scored_records[: min(3, len(scored_records))]
            weights = np.array([max(record.quality_score, 1e-6) for _, record in top_records])
            scores = np.array([score for score, _ in top_records])
            person_similarity = float(np.average(scores, weights=weights))
            best_score, best_record = scored_records[0]
            person_candidates.append(
                IdentityCandidate(
                    person_id=person_id,
                    display_name=self._store.display_names.get(person_id),
                    similarity=person_similarity,
                    matched_embedding_id=best_record.embedding_id,
                    template_quality=best_record.quality_score,
                    rank=0,
                )
            )
            _ = best_score
        person_candidates.sort(key=lambda candidate: candidate.similarity, reverse=True)
        for rank, candidate in enumerate(person_candidates, start=1):
            candidate.rank = rank
        return person_candidates
