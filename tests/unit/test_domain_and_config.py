from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from app import config
from app.config import FaceXSettings
from app.domain.common import ColourSpace
from app.domain.detections import AlignedFaceInput, FaceDetection, FacialLandmarks
from app.domain.embeddings import FaceEmbeddingResult
from app.domain.enrollment import PersonRecord


def test_settings_keep_recognition_thresholds_uncalibrated_by_default() -> None:
    settings = FaceXSettings()

    assert settings.ADAFACE_MATCH_THRESHOLD is None
    assert settings.ADAFACE_AMBIGUITY_MARGIN is None
    assert settings.MINIMUM_FACE_QUALITY is None


def test_dotenv_loader_sets_missing_values_without_overriding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temp_dir = Path("tests/.tmp")
    temp_dir.mkdir(exist_ok=True)
    dotenv_path = temp_dir / "dotenv_loader.env"
    dotenv_path.write_text(
        "\n".join(
            [
                "FACEX_TEST_DOTENV_VALUE=loaded",
                "FACEX_TEST_EXISTING_VALUE=from_file",
                "# comment",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("FACEX_TEST_DOTENV_VALUE", raising=False)
    monkeypatch.setenv("FACEX_TEST_EXISTING_VALUE", "from_env")

    config._load_dotenv(str(dotenv_path))

    assert config.getenv("FACEX_TEST_DOTENV_VALUE") == "loaded"
    assert config.getenv("FACEX_TEST_EXISTING_VALUE") == "from_env"


def test_face_detection_derives_dimensions_and_properties() -> None:
    detection = FaceDetection(
        bounding_box=(10, 20, 50, 80),
        confidence=0.8,
        landmarks=[(11.0, 21.0), (40.0, 21.0), (25.0, 35.0), (15.0, 60.0), (40.0, 60.0)],
    )

    assert detection.face_width == 40
    assert detection.face_height == 60
    assert detection.area == 2400
    assert detection.centre == (30.0, 50.0)
    assert detection.aspect_ratio == pytest.approx(40 / 60)


def test_landmarks_validate_shape_and_bounds() -> None:
    landmarks = FacialLandmarks.from_points(
        [(10, 10), (20, 10), (15, 15), (11, 25), (19, 25)],
        confidence=0.9,
    )

    assert landmarks.is_valid((40, 40, 3))
    assert landmarks.as_array().shape == (5, 2)


def test_aligned_face_input_requires_alignment_version() -> None:
    image = np.zeros((112, 112, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="alignment_version"):
        AlignedFaceInput(image=image, colour_space=ColourSpace.BGR, alignment_version="")


def test_embedding_repr_does_not_include_vector_values() -> None:
    result = FaceEmbeddingResult(embedding=np.array([0.1, 0.2], dtype=np.float32))

    text = repr(result)

    assert "0.1" not in text
    assert "embedding=" not in text


def test_domain_datetimes_must_be_timezone_aware() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        PersonRecord(display_name="Example", created_at=datetime(2026, 7, 14))
