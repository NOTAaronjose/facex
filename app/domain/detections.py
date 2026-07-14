"""Detection and alignment domain models."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from app.domain.common import ColourSpace


def _detection_id() -> str:
    return f"DET-{uuid.uuid4().hex[:12].upper()}"


@dataclass
class FaceDetection:
    """A single detected face in one frame."""

    detection_id: str = field(default_factory=_detection_id)
    bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    landmarks: list[tuple[float, float]] = field(default_factory=list)
    confidence: float = 0.0
    frame_number: int = 0
    timestamp: float = 0.0
    camera_id: str = ""
    face_width: int = 0
    face_height: int = 0
    quality_indicators: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bounding_box
        if x2 < x1 or y2 < y1:
            raise ValueError("bounding_box must be ordered as x1 <= x2 and y1 <= y2")
        computed_width = max(0, x2 - x1)
        computed_height = max(0, y2 - y1)
        if self.face_width == 0:
            self.face_width = computed_width
        if self.face_height == 0:
            self.face_height = computed_height
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0.0, 1.0]")
        if self.landmarks and len(self.landmarks) != 5:
            raise ValueError("FaceDetection landmarks must contain exactly 5 points")

    @property
    def area(self) -> int:
        """Face bounding-box area in pixels."""

        return self.face_width * self.face_height

    @property
    def centre(self) -> tuple[float, float]:
        """Centre point of the bounding box."""

        x1, y1, x2, y2 = self.bounding_box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def aspect_ratio(self) -> float:
        """Width-to-height ratio of the bounding box."""

        if self.face_height == 0:
            return 0.0
        return self.face_width / self.face_height


@dataclass
class FacialLandmarks:
    """Five-point facial landmarks from SCRFD detection."""

    left_eye: tuple[float, float] = (0.0, 0.0)
    right_eye: tuple[float, float] = (0.0, 0.0)
    nose: tuple[float, float] = (0.0, 0.0)
    left_mouth: tuple[float, float] = (0.0, 0.0)
    right_mouth: tuple[float, float] = (0.0, 0.0)
    confidence: float = 0.0

    @classmethod
    def from_points(
        cls,
        points: list[tuple[float, float]] | np.ndarray,
        confidence: float = 0.0,
    ) -> FacialLandmarks:
        """Build landmarks from five ordered points."""

        array = np.asarray(points, dtype=np.float32)
        if array.shape != (5, 2):
            raise ValueError(f"Expected landmark shape (5, 2), got {array.shape}")
        return cls(
            left_eye=_point(array[0]),
            right_eye=_point(array[1]),
            nose=_point(array[2]),
            left_mouth=_point(array[3]),
            right_mouth=_point(array[4]),
            confidence=confidence,
        )

    def as_array(self) -> np.ndarray:
        """Return landmarks as a (5, 2) float32 array."""

        return np.array(
            [
                self.left_eye,
                self.right_eye,
                self.nose,
                self.left_mouth,
                self.right_mouth,
            ],
            dtype=np.float32,
        )

    def is_valid(self, frame_shape: tuple[int, ...] | None = None) -> bool:
        """Check that all landmark coordinates are finite, positive and in bounds."""

        points = self.as_array()
        if not bool(np.all(np.isfinite(points)) and np.all(points > 0)):
            return False
        if frame_shape is None:
            return True
        height, width = frame_shape[:2]
        return bool(
            np.all(points[:, 0] < width)
            and np.all(points[:, 1] < height)
        )


@dataclass
class AlignedFace:
    """An aligned, cropped BGR face image ready for embedding."""

    image: np.ndarray
    detection_id: str = ""
    landmarks: FacialLandmarks | None = None
    transformation_matrix: np.ndarray | None = None
    crop_size: tuple[int, int] = (112, 112)
    channel_order: str = "BGR"
    alignment_version: str = "five-point-alignment-v1"
    is_valid: bool = True
    rejection_reason: str | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        """Image shape."""

        return tuple(self.image.shape)

    def as_input(self) -> AlignedFaceInput:
        """Convert to the typed AdaFace input contract."""

        return AlignedFaceInput(
            image=self.image,
            colour_space=ColourSpace(self.channel_order),
            alignment_version=self.alignment_version,
        )


@dataclass(frozen=True)
class AlignedFaceInput:
    """Typed aligned-face input for the legacy AdaFace adapter."""

    image: np.ndarray
    colour_space: ColourSpace
    alignment_version: str

    def __post_init__(self) -> None:
        if not self.alignment_version:
            raise ValueError("alignment_version is required")
        if not isinstance(self.image, np.ndarray):
            raise TypeError(f"image must be a numpy array, got {type(self.image)!r}")

    def __repr__(self) -> str:
        """Avoid including image pixels in logs or errors."""

        return (
            "AlignedFaceInput("
            f"shape={self.image.shape}, dtype={self.image.dtype}, "
            f"colour_space={self.colour_space.value}, "
            f"alignment_version={self.alignment_version!r})"
        )


def face_detection_from_mapping(data: dict[str, Any]) -> FaceDetection:
    """Build a detection from a simple dictionary, useful for API adapters."""

    return FaceDetection(
        detection_id=str(data.get("detection_id") or _detection_id()),
        bounding_box=cast(tuple[int, int, int, int], tuple(data["bounding_box"])),
        landmarks=[tuple(point) for point in data.get("landmarks", [])],
        confidence=float(data.get("confidence", 0.0)),
        frame_number=int(data.get("frame_number", 0)),
        timestamp=float(data.get("timestamp", 0.0)),
        camera_id=str(data.get("camera_id", "")),
    )


def _point(values: np.ndarray) -> tuple[float, float]:
    return (float(values[0]), float(values[1]))
