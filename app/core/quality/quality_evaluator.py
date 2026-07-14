"""Face quality evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.domain.detections import AlignedFace, FaceDetection, FacialLandmarks
from app.domain.quality import FaceQualityResult


@dataclass(frozen=True)
class QualityConfig:
    """Configurable quality thresholds.

    minimum_face_quality and minimum_feature_norm are None by default because
    they require deployment calibration.
    """

    minimum_face_quality: float | None = None
    minimum_feature_norm: float | None = None
    minimum_face_width: int = 40
    minimum_face_height: int = 40
    maximum_yaw_degrees: float = 45.0
    maximum_pitch_degrees: float = 30.0
    maximum_roll_degrees: float = 30.0
    blur_reference_variance: float = 500.0


class FaceQualityEvaluator:
    """Evaluate aligned-face quality for recognition suitability."""

    _WEIGHTS = {
        "detection_score": 0.10,
        "landmark_score": 0.05,
        "face_size_score": 0.15,
        "blur_score": 0.15,
        "brightness_score": 0.05,
        "contrast_score": 0.05,
        "overexposure_score": 0.03,
        "underexposure_score": 0.03,
        "pose_score": 0.18,
        "occlusion_score": 0.05,
        "crop_score": 0.05,
        "motion_blur_score": 0.03,
        "border_distance_score": 0.03,
    }

    def __init__(self, config: QualityConfig) -> None:
        self._config = config

    def evaluate(
        self,
        aligned_face: AlignedFace,
        detection: FaceDetection,
    ) -> FaceQualityResult:
        """Evaluate pre-embedding quality for an aligned face."""

        result = FaceQualityResult()
        if not aligned_face.is_valid:
            result.rejection_reasons.append(aligned_face.rejection_reason or "alignment_failed")
            return result
        image = aligned_face.image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result.detection_score = float(np.clip(detection.confidence, 0.0, 1.0))
        result.face_width_px = detection.face_width
        result.face_height_px = detection.face_height
        result.laplacian_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        result.mean_brightness = float(gray.mean())
        result.pixel_std = float(gray.std())
        result.blur_score = self._score_blur(result.laplacian_variance)
        result.brightness_score = self._score_brightness(result.mean_brightness)
        result.contrast_score = self._score_contrast(result.pixel_std)
        result.face_size_score = self._score_face_size(detection)
        result.landmark_score = self._score_landmarks(aligned_face.landmarks)
        result.pose_score = self._score_pose(aligned_face.landmarks, result)
        result.occlusion_score = self._score_occlusion(aligned_face)
        result.crop_score = self._score_crop(aligned_face)
        result.motion_blur_score = self._score_motion_blur(gray)
        result.border_distance_score = self._score_border_distance(detection)
        result.overexposure_score = self._score_fraction(gray, high=True)
        result.underexposure_score = self._score_fraction(gray, high=False)
        result.overall_score = self._weighted_score(result)
        result.suitable_for_recognition = self._check_suitability(result)
        return result

    def update_with_feature_norm(
        self,
        result: FaceQualityResult,
        feature_norm: float,
    ) -> FaceQualityResult:
        """Update quality with the model-provided AdaFace feature norm."""

        result.adaface_feature_norm = float(feature_norm)
        if (
            self._config.minimum_feature_norm is not None
            and feature_norm < self._config.minimum_feature_norm
        ):
            result.suitable_for_recognition = False
            if "feature_norm_below_calibrated_minimum" not in result.rejection_reasons:
                result.rejection_reasons.append("feature_norm_below_calibrated_minimum")
        return result

    def _score_blur(self, variance: float) -> float:
        return float(np.clip(variance / self._config.blur_reference_variance, 0.0, 1.0))

    @staticmethod
    def _score_brightness(mean: float) -> float:
        if 80.0 <= mean <= 200.0:
            return 1.0
        if mean < 80.0:
            return float(np.clip(mean / 80.0, 0.0, 1.0))
        return float(np.clip((255.0 - mean) / 55.0, 0.0, 1.0))

    @staticmethod
    def _score_contrast(std: float) -> float:
        return float(np.clip(std / 64.0, 0.0, 1.0))

    def _score_face_size(self, detection: FaceDetection) -> float:
        width_score = detection.face_width / self._config.minimum_face_width
        height_score = detection.face_height / self._config.minimum_face_height
        return float(np.clip(min(width_score, height_score), 0.0, 1.0))

    @staticmethod
    def _score_landmarks(landmarks: FacialLandmarks | None) -> float:
        if landmarks is None:
            return 0.0
        return 1.0 if landmarks.is_valid() else 0.0

    def _score_pose(
        self,
        landmarks: FacialLandmarks | None,
        result: FaceQualityResult,
    ) -> float:
        if landmarks is None or not landmarks.is_valid():
            return 0.0
        points = landmarks.as_array()
        left_eye, right_eye, nose, left_mouth, right_mouth = points
        eye_delta = right_eye - left_eye
        result.estimated_roll = math.degrees(math.atan2(float(eye_delta[1]), float(eye_delta[0])))
        eye_center = (left_eye + right_eye) / 2.0
        mouth_center = (left_mouth + right_mouth) / 2.0
        face_midline = mouth_center - eye_center
        horizontal_offset = float(nose[0] - eye_center[0])
        vertical_extent = max(1.0, float(np.linalg.norm(face_midline)))
        result.estimated_yaw = math.degrees(math.atan2(horizontal_offset, vertical_extent))
        expected_nose_y = eye_center[1] + vertical_extent * 0.45
        result.estimated_pitch = math.degrees(
            math.atan2(float(nose[1] - expected_nose_y), vertical_extent)
        )
        yaw_score = 1.0 - abs(result.estimated_yaw) / self._config.maximum_yaw_degrees
        pitch_score = 1.0 - abs(result.estimated_pitch) / self._config.maximum_pitch_degrees
        roll_score = 1.0 - abs(result.estimated_roll) / self._config.maximum_roll_degrees
        return float(np.clip(min(yaw_score, pitch_score, roll_score), 0.0, 1.0))

    @staticmethod
    def _score_occlusion(aligned_face: AlignedFace) -> float:
        if aligned_face.landmarks is None:
            return 0.0
        points = aligned_face.landmarks.as_array()
        if aligned_face.transformation_matrix is not None:
            homogenous = np.hstack([points, np.ones((points.shape[0], 1), dtype=np.float32)])
            points = homogenous @ aligned_face.transformation_matrix.T
        height, width = aligned_face.image.shape[:2]
        margin = 2.0
        in_crop = (
            (points[:, 0] >= margin)
            & (points[:, 0] <= width - margin)
            & (points[:, 1] >= margin)
            & (points[:, 1] <= height - margin)
        )
        return float(np.mean(in_crop))

    @staticmethod
    def _score_crop(aligned_face: AlignedFace) -> float:
        if aligned_face.image.shape != (112, 112, 3):
            return 0.0
        return 1.0 if float(aligned_face.image.std()) >= 1.0 else 0.0

    @staticmethod
    def _score_motion_blur(gray: np.ndarray) -> float:
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        energy_x = float(np.mean(np.abs(sobel_x)))
        energy_y = float(np.mean(np.abs(sobel_y)))
        if max(energy_x, energy_y) <= 1e-6:
            return 0.0
        directional_ratio = min(energy_x, energy_y) / max(energy_x, energy_y)
        return float(np.clip(directional_ratio * 1.5, 0.0, 1.0))

    @staticmethod
    def _score_border_distance(detection: FaceDetection) -> float:
        x1, y1, _x2, _y2 = detection.bounding_box
        min_distance = min(x1, y1)
        return float(np.clip(min_distance / 20.0, 0.0, 1.0))

    @staticmethod
    def _score_fraction(gray: np.ndarray, high: bool) -> float:
        fraction = float(np.mean(gray > 250)) if high else float(np.mean(gray < 5))
        return float(np.clip(1.0 - fraction / 0.15, 0.0, 1.0))

    def _weighted_score(self, result: FaceQualityResult) -> float:
        value = 0.0
        for field_name, weight in self._WEIGHTS.items():
            value += getattr(result, field_name) * weight
        return float(np.clip(value, 0.0, 1.0))

    def _check_suitability(self, result: FaceQualityResult) -> bool:
        if self._config.minimum_face_quality is None:
            result.rejection_reasons.append("minimum_face_quality_requires_calibration")
            return False
        if result.face_width_px < self._config.minimum_face_width:
            result.rejection_reasons.append("face_width_below_minimum")
        if result.face_height_px < self._config.minimum_face_height:
            result.rejection_reasons.append("face_height_below_minimum")
        if result.overall_score < self._config.minimum_face_quality:
            result.rejection_reasons.append("quality_below_calibrated_minimum")
        return not result.rejection_reasons
