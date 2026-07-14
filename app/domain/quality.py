"""Face-quality domain model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FaceQualityResult:
    """Comprehensive face quality assessment result."""

    overall_score: float = 0.0
    blur_score: float = 0.0
    brightness_score: float = 0.0
    contrast_score: float = 0.0
    pose_score: float = 0.0
    face_size_score: float = 0.0
    landmark_score: float = 0.0
    detection_score: float = 0.0
    occlusion_score: float = 0.0
    crop_score: float = 0.0
    motion_blur_score: float = 0.0
    border_distance_score: float = 0.0
    overexposure_score: float = 0.0
    underexposure_score: float = 0.0

    laplacian_variance: float = 0.0
    mean_brightness: float = 0.0
    pixel_std: float = 0.0
    estimated_yaw: float = 0.0
    estimated_pitch: float = 0.0
    estimated_roll: float = 0.0
    face_width_px: int = 0
    face_height_px: int = 0

    adaface_feature_norm: float | None = None

    suitable_for_recognition: bool = False
    rejection_reasons: list[str] = field(default_factory=list)

    @property
    def is_sufficient(self) -> bool:
        """Whether quality is suitable and no rejection reason is present."""

        return self.suitable_for_recognition and not self.rejection_reasons
