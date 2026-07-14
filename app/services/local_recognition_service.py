"""Local image recognition service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from app.core.alignment.face_aligner import FaceAligner
from app.core.detection.base import FaceDetector
from app.core.embedding.base import FaceEmbedder
from app.core.quality.quality_evaluator import FaceQualityEvaluator
from app.core.recognition.identity_matcher import IdentityMatcher
from app.core.temporal.identity_manager import TemporalIdentityManager
from app.core.tracking.base import FaceTracker
from app.domain.events import PipelineResult
from app.domain.identities import IdentityMatch, IdentityStatus
from app.services.image_io import load_bgr_image
from app.utils.time import utc_timestamp


@dataclass
class LocalImageRecognitionService:
    """Recognise enrolled people from local image files."""

    detector: FaceDetector
    tracker: FaceTracker
    aligner: FaceAligner
    quality_evaluator: FaceQualityEvaluator
    embedder: FaceEmbedder
    matcher: IdentityMatcher
    temporal_manager: TemporalIdentityManager
    camera_id: str = "local-image"

    def recognise_image(
        self,
        path: str | Path,
        frame_number: int,
    ) -> PipelineResult:
        """Run the Phase 1 local image recognition pipeline."""

        frame = load_bgr_image(path)
        return self.recognise_frame(frame, frame_number)

    def recognise_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
    ) -> PipelineResult:
        """Run the Phase 1 recognition pipeline on one BGR video frame."""

        start = perf_counter()
        timestamp = utc_timestamp()
        detection_start = perf_counter()
        detections = self.detector.detect(
            frame,
            frame_number=frame_number,
            camera_id=self.camera_id,
        )
        detection_ms = (perf_counter() - detection_start) * 1000.0
        tracking_start = perf_counter()
        tracks = self.tracker.update(detections, frame_number=frame_number)
        tracking_ms = (perf_counter() - tracking_start) * 1000.0
        alignment_ms = 0.0
        quality_ms = 0.0
        embedding_ms = 0.0
        matching_ms = 0.0
        results: list[dict[str, object]] = []
        for track in tracks:
            alignment_start = perf_counter()
            aligned = self.aligner.align_batch(frame, [track.detection])[0]
            alignment_ms += (perf_counter() - alignment_start) * 1000.0
            quality_start = perf_counter()
            quality = self.quality_evaluator.evaluate(aligned, track.detection)
            quality_ms += (perf_counter() - quality_start) * 1000.0
            identity_status = IdentityStatus.INSUFFICIENT_QUALITY.value
            match = None
            if aligned.is_valid and quality.suitable_for_recognition:
                embedding_start = perf_counter()
                embedding = self.embedder.embed(aligned.as_input())
                self.quality_evaluator.update_with_feature_norm(quality, embedding.feature_norm)
                embedding_ms += (perf_counter() - embedding_start) * 1000.0
                matching_start = perf_counter()
                match = self.matcher.match(embedding, quality)
                state = self.temporal_manager.update(
                    track_id=track.track_id,
                    match_result=match,
                    quality=quality,
                    frame_number=frame_number,
                    timestamp=timestamp,
                    query_embedding=embedding.embedding if embedding.is_valid else None,
                )
                matching_ms += (perf_counter() - matching_start) * 1000.0
                identity_status = state.identity_status.value
            else:
                state = self.temporal_manager.update(
                    track_id=track.track_id,
                    match_result=self._insufficient_quality_match(quality.overall_score),
                    quality=quality,
                    frame_number=frame_number,
                    timestamp=timestamp,
                )
                identity_status = state.identity_status.value
            results.append(
                {
                    "detection_id": track.detection.detection_id,
                    "track_id": track.track_id,
                    "person_id": match.person_id if match else None,
                    "display_name": match.display_name if match else None,
                    "identity_status": identity_status,
                    "match_decision": match.decision if match else "INSUFFICIENT_QUALITY",
                    "similarity_score": match.best_similarity if match else None,
                    "quality_score": quality.overall_score,
                    "feature_norm": quality.adaface_feature_norm,
                    "bounding_box": track.detection.bounding_box,
                    "confidence": track.detection.confidence,
                }
            )
        return PipelineResult(
            camera_id=self.camera_id,
            frame_number=frame_number,
            timestamp=timestamp,
            detections=results,
            processing_time_ms=(perf_counter() - start) * 1000.0,
            detection_time_ms=detection_ms,
            tracking_time_ms=tracking_ms,
            alignment_time_ms=alignment_ms,
            quality_time_ms=quality_ms,
            embedding_time_ms=embedding_ms,
            matching_time_ms=matching_ms,
        )

    @staticmethod
    def _insufficient_quality_match(quality_score: float) -> IdentityMatch:
        from app.domain.identities import IdentityDecision, IdentityMatch

        return IdentityMatch(
            decision=IdentityDecision.INSUFFICIENT_QUALITY.value,
            quality_score=quality_score,
            reason="Face quality insufficient",
        )
