from __future__ import annotations

import numpy as np
import pytest

from app.core.embedding.adaface_preprocessor import AdaFacePreprocessor
from app.core.recognition.similarity import cosine_similarity, l2_normalise
from app.domain.common import ColourSpace
from app.domain.detections import AlignedFaceInput


def _face() -> np.ndarray:
    image = np.zeros((112, 112, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(112, dtype=np.uint8)[:, None]
    image[:, :, 1] = np.arange(112, dtype=np.uint8)[None, :]
    image[:, :, 2] = 200
    return image


def test_legacy_adaface_preprocess_array_contract() -> None:
    preprocessor = AdaFacePreprocessor()
    face = AlignedFaceInput(
        image=_face(),
        colour_space=ColourSpace.BGR,
        alignment_version="five-point-alignment-v1",
    )

    tensor = preprocessor.preprocess_array(face)

    assert tensor.shape == (1, 3, 112, 112)
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]
    assert tensor[0, 0, 0, 0] == pytest.approx((_face()[0, 0, 0] - 127.5) / 127.5)


def test_preprocessor_rejects_rgb_float_wrong_shape_and_blank() -> None:
    preprocessor = AdaFacePreprocessor()
    image = _face()

    with pytest.raises(ValueError, match="Expected BGR"):
        preprocessor.preprocess_array(
            AlignedFaceInput(image=image, colour_space=ColourSpace.RGB, alignment_version="v")
        )
    with pytest.raises(ValueError, match="uint8"):
        preprocessor.preprocess_array(
            AlignedFaceInput(
                image=image.astype(np.float32) / 255.0,
                colour_space=ColourSpace.BGR,
                alignment_version="v",
            )
        )
    with pytest.raises(ValueError, match="112"):
        preprocessor.preprocess_array(
            AlignedFaceInput(
                image=np.zeros((100, 112, 3), dtype=np.uint8),
                colour_space=ColourSpace.BGR,
                alignment_version="v",
            )
        )
    with pytest.raises(ValueError, match="Near-uniform"):
        preprocessor.preprocess_array(
            AlignedFaceInput(
                image=np.zeros((112, 112, 3), dtype=np.uint8),
                colour_space=ColourSpace.BGR,
                alignment_version="v",
            )
        )


def test_preprocessor_single_and_batch_arrays_match() -> None:
    preprocessor = AdaFacePreprocessor()
    face = AlignedFaceInput(
        image=_face(),
        colour_space=ColourSpace.BGR,
        alignment_version="five-point-alignment-v1",
    )

    single = preprocessor.preprocess_array(face)
    batch = preprocessor.preprocess_batch_array([face])

    np.testing.assert_allclose(single, batch)


def test_l2_normalise_and_cosine_similarity() -> None:
    a = l2_normalise(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    b = l2_normalise(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    c = l2_normalise(np.array([-1.0, 0.0, 0.0], dtype=np.float32))

    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) == pytest.approx(0.0)
    assert cosine_similarity(a, c) == pytest.approx(-1.0)


def test_l2_normalise_rejects_zero_vector() -> None:
    with pytest.raises(ValueError, match="zero"):
        l2_normalise(np.zeros(3, dtype=np.float32))
