"""Local image-based person enrollment."""

from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.alignment.face_aligner import FaceAligner
from app.core.detection.base import FaceDetector
from app.core.embedding.base import FaceEmbedder
from app.core.embedding.embedding_validator import EmbeddingValidator
from app.core.quality.quality_evaluator import FaceQualityEvaluator
from app.core.recognition.identity_matcher import InMemoryEmbeddingStore
from app.core.recognition.similarity import cosine_similarity, l2_normalise
from app.core.tracking.base import FaceTracker
from app.domain.embeddings import EmbeddingRecord, FaceEmbeddingResult
from app.domain.enrollment import (
    ConsentStatus,
    EnrollmentResult,
    EnrollmentSample,
    EnrollmentStatus,
    PersonRecord,
    SampleRejectionReason,
)
from app.errors import EnrollmentError
from app.services.image_io import load_bgr_image
from app.utils.time import utc_now


@dataclass(frozen=True)
class EnrollmentConfig:
    """Local enrollment configuration."""

    minimum_images: int = 3
    maximum_images: int = 20
    minimum_pairwise_similarity: float | None = None
    representative_template_count: int = 5

    def require_calibrated(self, sample_count: int | None = None) -> None:
        """Require calibrated enrollment consistency threshold."""

        count = self.minimum_images if sample_count is None else sample_count
        if count > 1 and self.minimum_pairwise_similarity is None:
            raise EnrollmentError(
                "FACEX-ENROLLMENT-005",
                "minimum_pairwise_similarity requires calibration before enrollment",
            )


class EnrollmentOutlierDetector:
    """Detect outlier embeddings during enrollment."""

    def __init__(self, min_pairwise_similarity: float) -> None:
        self._min_similarity = min_pairwise_similarity

    def detect_outliers(
        self,
        embeddings: list[np.ndarray],
        quality_scores: list[float],
    ) -> list[int]:
        """Return indices of outlier embeddings."""

        _ = quality_scores
        n = len(embeddings)
        if n < 3:
            return []
        outliers: list[int] = []
        for i in range(n):
            low_count = 0
            for j in range(n):
                if i == j:
                    continue
                if cosine_similarity(embeddings[i], embeddings[j]) < self._min_similarity:
                    low_count += 1
            if low_count > n // 2:
                outliers.append(i)
        return outliers


class LocalEnrollmentService:
    """Enroll a consenting person from local image files."""

    def __init__(
        self,
        detector: FaceDetector,
        tracker: FaceTracker,
        aligner: FaceAligner,
        quality_evaluator: FaceQualityEvaluator,
        embedder: FaceEmbedder,
        embedding_store: InMemoryEmbeddingStore,
        config: EnrollmentConfig,
        validator: EmbeddingValidator | None = None,
    ) -> None:
        self._detector = detector
        self._tracker = tracker
        self._aligner = aligner
        self._quality_evaluator = quality_evaluator
        self._embedder = embedder
        self._embedding_store = embedding_store
        self._config = config
        self._validator = validator or EmbeddingValidator()
        self._frame_counter = itertools.count(1)

    def enroll_person(
        self,
        display_name: str,
        image_paths: list[str | Path],
        consent_reference: str,
        created_by: str | None = None,
    ) -> EnrollmentResult:
        """Enroll one person from local images."""

        self._config.require_calibrated(len(image_paths))
        if not display_name:
            raise EnrollmentError("FACEX-ENROLLMENT-006", "display_name is required")
        if len(image_paths) < self._config.minimum_images:
            raise EnrollmentError(
                "FACEX-ENROLLMENT-007",
                f"At least {self._config.minimum_images} enrollment images are required",
            )
        if len(image_paths) > self._config.maximum_images:
            raise EnrollmentError(
                "FACEX-ENROLLMENT-008",
                f"At most {self._config.maximum_images} enrollment images are allowed",
            )
        person_id = f"PERSON-{uuid.uuid4().hex[:12].upper()}"
        session_id = f"ENROLL-{uuid.uuid4().hex[:12].upper()}"
        person = PersonRecord(
            person_id=person_id,
            display_name=display_name,
            consent_status=ConsentStatus.GRANTED,
            consent_recorded_at=utc_now(),
            created_at=utc_now(),
            created_by=created_by,
        )
        samples: list[EnrollmentSample] = []
        accepted_results: list[tuple[EnrollmentSample, FaceEmbeddingResult]] = []
        for path in image_paths:
            sample, embedding = self._process_sample(session_id, path)
            samples.append(sample)
            if sample.is_accepted and embedding is not None:
                accepted_results.append((sample, embedding))
        accepted_embeddings = [result.embedding for _, result in accepted_results]
        quality_scores = [sample.quality_score for sample, _ in accepted_results]
        min_similarity = self._config.minimum_pairwise_similarity
        outliers: list[int] = []
        if min_similarity is not None:
            outliers = EnrollmentOutlierDetector(min_similarity).detect_outliers(
                accepted_embeddings,
                quality_scores,
            )
        for index in outliers:
            sample, _ = accepted_results[index]
            sample.is_accepted = False
            sample.rejection_reason = SampleRejectionReason.OUTLIER
        accepted_results = [
            item for index, item in enumerate(accepted_results) if index not in set(outliers)
        ]
        if len(accepted_results) < self._config.minimum_images:
            return EnrollmentResult(
                enrollment_session_id=session_id,
                person_id=person_id,
                status=EnrollmentStatus.FAILED,
                started_at=person.created_at,
                completed_at=utc_now(),
                total_samples=len(samples),
                accepted_samples=sum(sample.is_accepted for sample in samples),
                rejected_samples=sum(sample.is_rejected for sample in samples),
                samples=samples,
                outlier_count=len(outliers),
                consent_reference=consent_reference,
                created_by=created_by,
                error_message="Not enough accepted enrollment samples after quality/outlier checks",
            )
        pairwise = self._pairwise_similarities([result.embedding for _, result in accepted_results])
        if pairwise and min_similarity is not None and min(pairwise) < min_similarity:
            for sample, _ in accepted_results:
                sample.rejection_reason = SampleRejectionReason.IDENTITY_MISMATCH
                sample.is_accepted = False
            return EnrollmentResult(
                enrollment_session_id=session_id,
                person_id=person_id,
                status=EnrollmentStatus.FAILED,
                started_at=person.created_at,
                completed_at=utc_now(),
                total_samples=len(samples),
                accepted_samples=0,
                rejected_samples=len(samples),
                samples=samples,
                minimum_pairwise_similarity=min(pairwise),
                average_pairwise_similarity=float(np.mean(pairwise)),
                consent_reference=consent_reference,
                created_by=created_by,
                error_message=(
                    "Accepted samples are below calibrated identity-consistency threshold"
                ),
            )
        records, centroid_id, representative_ids = self._build_records(
            person_id,
            accepted_results,
            display_name,
        )
        self._embedding_store.extend(records, display_name=display_name)
        person.embedding_count = len(records)
        person.active_embedding_count = len(records)
        _ = person
        return EnrollmentResult(
            enrollment_session_id=session_id,
            person_id=person_id,
            status=EnrollmentStatus.COMPLETED,
            started_at=person.created_at,
            completed_at=utc_now(),
            total_samples=len(samples),
            accepted_samples=sum(sample.is_accepted for sample in samples),
            rejected_samples=sum(sample.is_rejected for sample in samples),
            samples=samples,
            centroid_embedding_id=centroid_id,
            representative_embedding_ids=representative_ids,
            average_pairwise_similarity=float(np.mean(pairwise)) if pairwise else 1.0,
            minimum_pairwise_similarity=float(min(pairwise)) if pairwise else 1.0,
            outlier_count=len(outliers),
            consent_reference=consent_reference,
            created_by=created_by,
        )

    def _process_sample(
        self,
        session_id: str,
        path: str | Path,
    ) -> tuple[EnrollmentSample, FaceEmbeddingResult | None]:
        frame_number = next(self._frame_counter)
        sample = EnrollmentSample(
            sample_id=f"SAMPLE-{uuid.uuid4().hex[:12].upper()}",
            enrollment_session_id=session_id,
            source_reference=str(path),
            created_at=utc_now(),
        )
        frame = load_bgr_image(path)
        detections = self._detector.detect(
            frame,
            frame_number=frame_number,
            camera_id="local-enroll",
        )
        self._tracker.update(detections, frame_number=frame_number)
        if not detections:
            sample.rejection_reason = SampleRejectionReason.NO_FACE
            return sample, None
        if len(detections) > 1:
            sample.rejection_reason = SampleRejectionReason.MULTIPLE_FACES
            return sample, None
        aligned = self._aligner.align_batch(frame, detections)[0]
        if not aligned.is_valid:
            sample.rejection_reason = SampleRejectionReason.ALIGNMENT_FAILED
            return sample, None
        quality = self._quality_evaluator.evaluate(aligned, detections[0])
        if not quality.suitable_for_recognition:
            sample.quality_score = quality.overall_score
            sample.rejection_reason = SampleRejectionReason.LOW_QUALITY
            return sample, None
        embedding = self._embedder.embed(aligned.as_input())
        self._quality_evaluator.update_with_feature_norm(quality, embedding.feature_norm)
        if not quality.suitable_for_recognition:
            sample.quality_score = quality.overall_score
            sample.rejection_reason = SampleRejectionReason.LOW_QUALITY
            return sample, None
        validation = self._validator.validate(embedding)
        if not validation.is_valid:
            sample.rejection_reason = SampleRejectionReason.EMBEDDING_FAILED
            return sample, None
        sample.quality_score = quality.overall_score
        sample.is_accepted = True
        sample.embedding_id = f"EMB-{uuid.uuid4().hex[:12].upper()}"
        return sample, embedding

    def _build_records(
        self,
        person_id: str,
        accepted_results: list[tuple[EnrollmentSample, FaceEmbeddingResult]],
        display_name: str,
    ) -> tuple[list[EmbeddingRecord], str, list[str]]:
        records: list[EmbeddingRecord] = []
        vectors = [embedding.embedding for _, embedding in accepted_results]
        centroid_vector = l2_normalise(np.mean(np.vstack(vectors), axis=0))
        exemplar = accepted_results[0][1]
        centroid_result = FaceEmbeddingResult(
            embedding=centroid_vector,
            feature_norm=float(
                np.mean([embedding.feature_norm for _, embedding in accepted_results])
            ),
            model_family=exemplar.model_family,
            model_name=exemplar.model_name,
            model_version=exemplar.model_version,
            checkpoint_identifier=exemplar.checkpoint_identifier,
            checkpoint_hash=exemplar.checkpoint_hash,
            embedding_dimension=exemplar.embedding_dimension,
            preprocessing_version=exemplar.preprocessing_version,
            alignment_version=exemplar.alignment_version,
            is_valid=True,
        )
        centroid_id = f"EMB-{uuid.uuid4().hex[:12].upper()}"
        records.append(
            EmbeddingRecord.from_result(
                centroid_result,
                person_id=person_id,
                embedding_id=centroid_id,
                quality_score=float(
                    np.mean([sample.quality_score for sample, _ in accepted_results])
                ),
                is_centroid=True,
                source_reference="enrollment_centroid",
            )
        )
        representatives = sorted(
            accepted_results,
            key=lambda item: item[0].quality_score,
            reverse=True,
        )[: self._config.representative_template_count]
        representative_ids: list[str] = []
        for sample, embedding in representatives:
            embedding_id = sample.embedding_id or f"EMB-{uuid.uuid4().hex[:12].upper()}"
            representative_ids.append(embedding_id)
            records.append(
                EmbeddingRecord.from_result(
                    embedding,
                    person_id=person_id,
                    embedding_id=embedding_id,
                    quality_score=sample.quality_score,
                    source_reference=sample.source_reference,
                )
            )
        _ = display_name
        return records, centroid_id, representative_ids

    @staticmethod
    def _pairwise_similarities(embeddings: list[np.ndarray]) -> list[float]:
        values: list[float] = []
        for left, right in itertools.combinations(embeddings, 2):
            values.append(cosine_similarity(left, right))
        return values
