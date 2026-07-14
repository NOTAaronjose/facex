"""Five-point similarity-transform face alignment."""

from __future__ import annotations

import cv2
import numpy as np

from app.core.alignment.reference_landmarks import ALIGNMENT_VERSION, REFERENCE_LANDMARKS_112
from app.domain.detections import AlignedFace, FaceDetection, FacialLandmarks


class FaceAligner:
    """Align detected faces into 112x112 BGR crops for legacy AdaFace."""

    def __init__(
        self,
        output_size: tuple[int, int] = (112, 112),
        reference_landmarks: np.ndarray = REFERENCE_LANDMARKS_112,
        alignment_version: str = ALIGNMENT_VERSION,
    ) -> None:
        self._output_size = output_size
        self._reference_landmarks = np.asarray(reference_landmarks, dtype=np.float32)
        self._alignment_version = alignment_version
        if self._reference_landmarks.shape != (5, 2):
            raise ValueError("reference_landmarks must have shape (5, 2)")

    def align(
        self,
        frame: np.ndarray,
        landmarks: FacialLandmarks,
        detection_id: str = "",
    ) -> AlignedFace:
        """Align a single face from the full BGR frame."""

        self._validate_frame(frame)
        if not landmarks.is_valid(frame.shape):
            return self._invalid(detection_id, "Invalid landmarks")
        source_points = landmarks.as_array()
        matrix, inliers = cv2.estimateAffinePartial2D(
            source_points,
            self._reference_landmarks,
            method=cv2.LMEDS,
        )
        if matrix is None or matrix.shape != (2, 3):
            return self._invalid(detection_id, "Transformation estimation failed")
        if inliers is not None and int(inliers.sum()) < 3:
            return self._invalid(detection_id, "Degenerate landmark transformation")
        aligned = cv2.warpAffine(
            frame,
            matrix,
            self._output_size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if aligned.shape != (self._output_size[1], self._output_size[0], 3):
            return self._invalid(detection_id, "Aligned crop has invalid shape")
        if aligned.dtype != np.uint8:
            aligned = np.clip(aligned, 0, 255).astype(np.uint8)
        return AlignedFace(
            image=aligned,
            detection_id=detection_id,
            landmarks=landmarks,
            transformation_matrix=matrix.astype(np.float32),
            crop_size=self._output_size,
            channel_order="BGR",
            alignment_version=self._alignment_version,
            is_valid=True,
        )

    def align_batch(
        self,
        frame: np.ndarray,
        detections: list[FaceDetection],
    ) -> list[AlignedFace]:
        """Align all detected faces in a frame."""

        aligned: list[AlignedFace] = []
        for detection in detections:
            try:
                landmarks = FacialLandmarks.from_points(
                    detection.landmarks,
                    confidence=detection.confidence,
                )
            except ValueError:
                aligned.append(self._invalid(detection.detection_id, "Detection landmarks invalid"))
                continue
            aligned.append(self.align(frame, landmarks, detection.detection_id))
        return aligned

    def _invalid(self, detection_id: str, reason: str) -> AlignedFace:
        return AlignedFace(
            image=np.zeros((self._output_size[1], self._output_size[0], 3), dtype=np.uint8),
            detection_id=detection_id,
            crop_size=self._output_size,
            channel_order="BGR",
            alignment_version=self._alignment_version,
            is_valid=False,
            rejection_reason=reason,
        )

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if not isinstance(frame, np.ndarray):
            raise TypeError(f"frame must be numpy array, got {type(frame)!r}")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected BGR frame shape (H, W, 3), got {frame.shape}")
        if frame.dtype != np.uint8:
            raise ValueError(f"Expected uint8 frame, got {frame.dtype}")
