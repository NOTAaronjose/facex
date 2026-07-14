from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.alignment.face_aligner import FaceAligner
from app.core.alignment.reference_landmarks import REFERENCE_LANDMARKS_112
from app.core.detection.base import FaceDetector
from app.core.embedding.base import FaceEmbedder
from app.core.quality.quality_evaluator import FaceQualityEvaluator, QualityConfig
from app.core.recognition.identity_matcher import (
    IdentityMatcher,
    InMemoryEmbeddingStore,
    MatchThresholds,
)
from app.core.temporal.identity_manager import TemporalConfig, TemporalIdentityManager
from app.core.tracking.bytetrack_tracker import ByteTrackConfig, ByteTrackFaceTracker
from app.domain.common import ColourSpace
from app.domain.detections import AlignedFaceInput, FaceDetection
from app.domain.embeddings import FaceEmbeddingResult
from app.services.enrollment_service import EnrollmentConfig, LocalEnrollmentService
from app.services.local_recognition_service import LocalImageRecognitionService
from app.services.prototype_database import PrototypeFaceDatabase


class FakeDetector(FaceDetector):
    def detect(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        camera_id: str = "",
    ) -> list[FaceDetection]:
        _ = frame
        return [
            FaceDetection(
                bounding_box=(8, 8, 104, 104),
                landmarks=[tuple(point) for point in REFERENCE_LANDMARKS_112],
                confidence=0.95,
                frame_number=frame_number,
                timestamp=float(frame_number),
                camera_id=camera_id,
                face_width=96,
                face_height=96,
            )
        ]

    def detect_batch(
        self,
        frames: list[np.ndarray],
        frame_numbers: list[int] | None = None,
        camera_id: str = "",
    ) -> list[list[FaceDetection]]:
        return [
            self.detect(frame, frame_numbers[index] if frame_numbers else index, camera_id)
            for index, frame in enumerate(frames)
        ]

    def get_model_info(self) -> dict[str, str]:
        return {"provider": "fake-scrfd"}

    def warm_up(self) -> None:
        return None


class FakeEmbedder(FaceEmbedder):
    def embed(self, aligned_face: AlignedFaceInput) -> FaceEmbeddingResult:
        assert aligned_face.colour_space is ColourSpace.BGR
        vector = np.zeros(512, dtype=np.float32)
        vector[0] = 1.0
        return FaceEmbeddingResult(
            embedding=vector,
            feature_norm=10.0,
            model_family="adaface",
            model_name="AdaFace IR-50",
            model_version="test-v1",
            checkpoint_identifier="adaface_ir50_ms1mv2",
            checkpoint_hash="a" * 64,
            embedding_dimension=512,
            preprocessing_version="legacy-adaface-bgr-112-v2",
            alignment_version=aligned_face.alignment_version,
            is_valid=True,
        )

    def embed_batch(self, aligned_faces: list[AlignedFaceInput]) -> list[FaceEmbeddingResult]:
        return [self.embed(face) for face in aligned_faces]

    def get_model_info(self) -> dict[str, str]:
        return {"provider": "fake-adaface"}

    def warm_up(self) -> None:
        return None


def _write_image(path: Path) -> None:
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(112, dtype=np.uint8)[:, None]
    image[:, :, 1] = np.arange(112, dtype=np.uint8)[None, :]
    image[:, :, 2] = 180
    cv2.imwrite(str(path), image)


def test_local_enrollment_and_multi_frame_recognition() -> None:
    scratch = Path("tests/.tmp/local_pipeline")
    scratch.mkdir(parents=True, exist_ok=True)
    paths = [scratch / f"face_{index}.png" for index in range(3)]
    for path in paths:
        _write_image(path)
    store = InMemoryEmbeddingStore()
    detector = FakeDetector()
    embedder = FakeEmbedder()
    aligner = FaceAligner()
    quality = FaceQualityEvaluator(QualityConfig(minimum_face_quality=0.1))
    tracker_for_enrollment = ByteTrackFaceTracker(
        ByteTrackConfig(track_high_threshold=0.5, new_track_threshold=0.5)
    )
    enrollment = LocalEnrollmentService(
        detector=detector,
        tracker=tracker_for_enrollment,
        aligner=aligner,
        quality_evaluator=quality,
        embedder=embedder,
        embedding_store=store,
        config=EnrollmentConfig(minimum_pairwise_similarity=0.8),
    )

    enrollment_result = enrollment.enroll_person("Alice", paths, consent_reference="consent-1")

    assert enrollment_result.status.value == "completed"
    assert len(store.records) == 4

    tracker = ByteTrackFaceTracker(
        ByteTrackConfig(track_high_threshold=0.5, new_track_threshold=0.5, match_threshold=0.2)
    )
    matcher = IdentityMatcher(
        store,
        MatchThresholds(match_threshold=0.8, ambiguity_margin=0.05, minimum_face_quality=0.1),
    )
    temporal = TemporalIdentityManager(
        TemporalConfig(
            minimum_confirmation_frames=3,
            confirmation_window_frames=5,
            identity_replacement_min_frames=3,
            identity_replacement_similarity_threshold=0.9,
        )
    )
    recognition = LocalImageRecognitionService(
        detector=detector,
        tracker=tracker,
        aligner=aligner,
        quality_evaluator=quality,
        embedder=embedder,
        matcher=matcher,
        temporal_manager=temporal,
    )

    statuses = [
        recognition.recognise_image(paths[0], frame_number=frame).detections[0]["identity_status"]
        for frame in range(1, 4)
    ]

    assert statuses[-1] == "RECOGNIZED"


def test_single_image_enrollment_persists_label_to_prototype_database() -> None:
    scratch = Path("tests/.tmp/prototype_database")
    scratch.mkdir(parents=True, exist_ok=True)
    image_path = scratch / "face.png"
    database_path = scratch / "facex.sqlite"
    if database_path.exists():
        database_path.unlink()
    _write_image(image_path)
    store = InMemoryEmbeddingStore()
    enrollment = LocalEnrollmentService(
        detector=FakeDetector(),
        tracker=ByteTrackFaceTracker(
            ByteTrackConfig(track_high_threshold=0.5, new_track_threshold=0.5)
        ),
        aligner=FaceAligner(),
        quality_evaluator=FaceQualityEvaluator(QualityConfig(minimum_face_quality=0.1)),
        embedder=FakeEmbedder(),
        embedding_store=store,
        config=EnrollmentConfig(minimum_images=1),
    )

    result = enrollment.enroll_person("Bob", [image_path], consent_reference="consent-2")
    database = PrototypeFaceDatabase(database_path)
    database.save_enrollment(result, "Bob", "consent-2", store.records)
    people = database.list_people()
    loaded_store = database.load_embedding_store()

    assert result.status.value == "completed"
    assert people[0].display_name == "Bob"
    assert people[0].active_embedding_count == 2
    assert loaded_store.display_names[result.person_id] == "Bob"
    assert len(loaded_store.records) == 2

    assert database.remove_person(result.person_id)
    assert database.list_people() == []
    removed_store = database.load_embedding_store()
    assert result.person_id not in removed_store.display_names
    assert removed_store.records == []
