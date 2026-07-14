from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.core.alignment.face_aligner import FaceAligner
from app.core.alignment.reference_landmarks import REFERENCE_LANDMARKS_112
from app.core.detection.postprocessing import (
    PreprocessInfo,
    SCRFDPostprocessor,
    non_max_suppression,
)
from app.core.embedding.model_loader import ModelFileMetadata, sha256_file
from app.core.quality.quality_evaluator import FaceQualityEvaluator, QualityConfig
from app.domain.detections import FaceDetection, FacialLandmarks


def _pattern_image() -> np.ndarray:
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(112, dtype=np.uint8)[:, None]
    image[:, :, 1] = np.arange(112, dtype=np.uint8)[None, :]
    image[:, :, 2] = 180
    return image


def test_five_point_alignment_preserves_112_bgr_crop() -> None:
    image = _pattern_image()
    landmarks = FacialLandmarks.from_points(REFERENCE_LANDMARKS_112)
    aligner = FaceAligner()

    aligned = aligner.align(image, landmarks, detection_id="DET-1")

    assert aligned.is_valid
    assert aligned.image.shape == (112, 112, 3)
    assert aligned.channel_order == "BGR"
    assert aligned.transformation_matrix is not None


def test_face_quality_requires_calibrated_minimum_by_default() -> None:
    image = _pattern_image()
    detection = FaceDetection(
        bounding_box=(10, 10, 102, 102),
        confidence=0.9,
        landmarks=[tuple(point) for point in REFERENCE_LANDMARKS_112],
    )
    aligned = FaceAligner().align(image, FacialLandmarks.from_points(REFERENCE_LANDMARKS_112))
    evaluator = FaceQualityEvaluator(QualityConfig())

    result = evaluator.evaluate(aligned, detection)

    assert not result.suitable_for_recognition
    assert "minimum_face_quality_requires_calibration" in result.rejection_reasons


def test_face_quality_accepts_when_calibrated_low_for_clean_image() -> None:
    image = _pattern_image()
    detection = FaceDetection(
        bounding_box=(10, 10, 102, 102),
        confidence=0.9,
        landmarks=[tuple(point) for point in REFERENCE_LANDMARKS_112],
    )
    aligned = FaceAligner().align(image, FacialLandmarks.from_points(REFERENCE_LANDMARKS_112))
    evaluator = FaceQualityEvaluator(QualityConfig(minimum_face_quality=0.1))

    result = evaluator.evaluate(aligned, detection)

    assert result.suitable_for_recognition
    assert 0.0 <= result.overall_score <= 1.0


def test_nms_filters_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)

    keep = non_max_suppression(boxes, scores, iou_threshold=0.5)

    assert keep == [0, 2]


def test_scrfd_flat_postprocessor_builds_detection() -> None:
    output = np.array(
        [
            [
                10,
                10,
                70,
                70,
                0.95,
                25,
                30,
                55,
                30,
                40,
                45,
                28,
                60,
                52,
                60,
            ]
        ],
        dtype=np.float32,
    )
    info = PreprocessInfo(
        scale=1.0,
        pad_left=0,
        pad_top=0,
        input_width=112,
        input_height=112,
        original_width=112,
        original_height=112,
    )
    post = SCRFDPostprocessor(
        input_size=(112, 112),
        detection_threshold=0.5,
        nms_threshold=0.4,
        minimum_face_width=20,
        minimum_face_height=20,
        maximum_faces_per_frame=20,
    )

    detections = post.decode([output], info, frame_number=4, camera_id="cam")

    assert len(detections) == 1
    assert detections[0].bounding_box == (10, 10, 70, 70)
    assert len(detections[0].landmarks) == 5


def test_sha256_file() -> None:
    scratch = Path("tests/.tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / "model.bin"
    path.write_bytes(b"facex")

    digest = sha256_file(path)

    assert digest == "d2ca226f64fa1080b1b113d2a8a60364ae38c21726849854a77493bf3c1cf2ec"


def test_model_metadata_requires_hash() -> None:
    metadata = ModelFileMetadata(path="x", checkpoint_hash="", checkpoint_identifier="id")

    with pytest.raises(ValueError, match="checkpoint_hash"):
        metadata.validate_common()
