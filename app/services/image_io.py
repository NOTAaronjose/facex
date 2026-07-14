"""Local image loading helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.errors import FaceXError


def load_bgr_image(path: str | Path) -> np.ndarray:
    """Load a local image as BGR uint8."""

    image_path = Path(path)
    if not image_path.exists():
        raise FaceXError("FACEX-IMAGE-001", f"Image file not found: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FaceXError("FACEX-IMAGE-002", f"Could not decode image: {image_path}")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise FaceXError("FACEX-IMAGE-003", f"Invalid decoded image shape: {image.shape}")
    return image
