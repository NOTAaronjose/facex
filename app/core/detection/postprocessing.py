"""SCRFD postprocessing and geometry utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.detections import FaceDetection
from app.utils.time import utc_timestamp


@dataclass(frozen=True)
class PreprocessInfo:
    """Information needed to project detections back to the original frame."""

    scale: float
    pad_left: int
    pad_top: int
    input_width: int
    input_height: int
    original_width: int
    original_height: int


def validate_bgr_frame(frame: np.ndarray) -> None:
    """Validate a BGR uint8 frame."""

    if not isinstance(frame, np.ndarray):
        raise TypeError(f"frame must be a numpy array, got {type(frame)!r}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected frame shape (H, W, 3), got {frame.shape}")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected uint8 frame, got {frame.dtype}")
    if frame.size == 0:
        raise ValueError("Empty frame")
    if not np.all(np.isfinite(frame)):
        raise ValueError("Frame contains non-finite values")


def bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Intersection-over-union for two x1,y1,x2,y2 boxes."""

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return float(intersection / union)


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Return kept indices after confidence-sorted NMS."""

    if boxes.size == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        ious = np.array(
            [
                bbox_iou(tuple(boxes[current]), tuple(boxes[index]))
                for index in remaining
            ],
            dtype=np.float32,
        )
        order = remaining[ious <= iou_threshold]
    return keep


def clip_box(
    box: np.ndarray,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Clip a floating-point box to image bounds."""

    x1, y1, x2, y2 = box
    return (
        int(np.clip(round(float(x1)), 0, width - 1)),
        int(np.clip(round(float(y1)), 0, height - 1)),
        int(np.clip(round(float(x2)), 0, width - 1)),
        int(np.clip(round(float(y2)), 0, height - 1)),
    )


class SCRFDPostprocessor:
    """Decode SCRFD outputs into FaceDetection records.

    The decoder supports the common InsightFace SCRFD ONNX output contract:
    three score tensors, three box-distance tensors, and three landmark tensors
    ordered by strides 8, 16 and 32.
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        detection_threshold: float,
        nms_threshold: float,
        minimum_face_width: int,
        minimum_face_height: int,
        maximum_faces_per_frame: int,
        strides: tuple[int, int, int] = (8, 16, 32),
        num_anchors: int = 2,
    ) -> None:
        self.input_size = input_size
        self.detection_threshold = detection_threshold
        self.nms_threshold = nms_threshold
        self.minimum_face_width = minimum_face_width
        self.minimum_face_height = minimum_face_height
        self.maximum_faces_per_frame = maximum_faces_per_frame
        self.strides = strides
        self.num_anchors = num_anchors

    def decode(
        self,
        outputs: list[np.ndarray],
        preprocess_info: PreprocessInfo,
        frame_number: int,
        camera_id: str,
        timestamp: float | None = None,
    ) -> list[FaceDetection]:
        """Decode raw SCRFD outputs."""

        if len(outputs) < 9:
            return self._decode_flat_output(
                outputs,
                preprocess_info,
                frame_number,
                camera_id,
                timestamp,
            )
        scores_by_stride = outputs[0:3]
        boxes_by_stride = outputs[3:6]
        landmarks_by_stride = outputs[6:9]
        boxes: list[np.ndarray] = []
        scores: list[float] = []
        landmarks: list[np.ndarray] = []

        for stride, raw_scores, raw_boxes, raw_landmarks in zip(
            self.strides,
            scores_by_stride,
            boxes_by_stride,
            landmarks_by_stride,
            strict=True,
        ):
            stride_scores = np.asarray(raw_scores).reshape(-1)
            stride_boxes = np.asarray(raw_boxes).reshape(-1, 4)
            stride_landmarks = np.asarray(raw_landmarks).reshape(-1, 10)
            centers = self._anchor_centers(stride)
            if stride_scores.shape[0] != centers.shape[0]:
                repeats = max(1, stride_scores.shape[0] // centers.shape[0])
                centers = np.repeat(centers, repeats, axis=0)

            selected = np.where(stride_scores >= self.detection_threshold)[0]
            for index in selected:
                center = centers[index]
                box_distances = stride_boxes[index] * stride
                decoded_box = np.array(
                    [
                        center[0] - box_distances[0],
                        center[1] - box_distances[1],
                        center[0] + box_distances[2],
                        center[1] + box_distances[3],
                    ],
                    dtype=np.float32,
                )
                decoded_landmarks = stride_landmarks[index].reshape(5, 2)
                decoded_landmarks = center + decoded_landmarks * stride
                boxes.append(decoded_box)
                scores.append(float(stride_scores[index]))
                landmarks.append(decoded_landmarks)

        return self._build_detections(
            boxes,
            scores,
            landmarks,
            preprocess_info,
            frame_number,
            camera_id,
            timestamp,
        )

    def _decode_flat_output(
        self,
        outputs: list[np.ndarray],
        preprocess_info: PreprocessInfo,
        frame_number: int,
        camera_id: str,
        timestamp: float | None,
    ) -> list[FaceDetection]:
        """Decode a simple Nx15/Nx16 output used by some exported wrappers."""

        if not outputs:
            return []
        array = np.asarray(outputs[0])
        if array.ndim == 3:
            array = array[0]
        if array.ndim != 2 or array.shape[1] < 15:
            raise ValueError("Unsupported SCRFD output format")
        scores = array[:, 4]
        selected = scores >= self.detection_threshold
        boxes = [row[:4].astype(np.float32) for row in array[selected]]
        landmarks = [row[5:15].reshape(5, 2).astype(np.float32) for row in array[selected]]
        return self._build_detections(
            boxes,
            [float(score) for score in scores[selected]],
            landmarks,
            preprocess_info,
            frame_number,
            camera_id,
            timestamp,
        )

    def _build_detections(
        self,
        boxes: list[np.ndarray],
        scores: list[float],
        landmarks: list[np.ndarray],
        preprocess_info: PreprocessInfo,
        frame_number: int,
        camera_id: str,
        timestamp: float | None,
    ) -> list[FaceDetection]:
        if not boxes:
            return []
        boxes_array = np.vstack(boxes).astype(np.float32)
        scores_array = np.asarray(scores, dtype=np.float32)
        keep = non_max_suppression(boxes_array, scores_array, self.nms_threshold)
        detections: list[FaceDetection] = []
        for index in keep:
            projected_box = self._project_box(boxes_array[index], preprocess_info)
            x1, y1, x2, y2 = projected_box
            width = max(0, x2 - x1)
            height = max(0, y2 - y1)
            if width < self.minimum_face_width or height < self.minimum_face_height:
                continue
            projected_landmarks = self._project_landmarks(landmarks[index], preprocess_info)
            detections.append(
                FaceDetection(
                    bounding_box=projected_box,
                    landmarks=[
                        (float(point[0]), float(point[1]))
                        for point in projected_landmarks
                    ],
                    confidence=float(scores_array[index]),
                    frame_number=frame_number,
                    timestamp=timestamp if timestamp is not None else utc_timestamp(),
                    camera_id=camera_id,
                    face_width=width,
                    face_height=height,
                )
            )
        detections.sort(key=lambda detection: detection.confidence, reverse=True)
        return detections[: self.maximum_faces_per_frame]

    def _anchor_centers(self, stride: int) -> np.ndarray:
        width, height = self.input_size
        feat_w = int(np.ceil(width / stride))
        feat_h = int(np.ceil(height / stride))
        shifts_x = np.arange(feat_w, dtype=np.float32) * stride
        shifts_y = np.arange(feat_h, dtype=np.float32) * stride
        grid_y, grid_x = np.meshgrid(shifts_y, shifts_x, indexing="ij")
        centers = np.stack((grid_x, grid_y), axis=-1).reshape(-1, 2)
        return np.repeat(centers, self.num_anchors, axis=0)

    @staticmethod
    def _project_box(box: np.ndarray, info: PreprocessInfo) -> tuple[int, int, int, int]:
        adjusted = box.copy()
        adjusted[[0, 2]] -= info.pad_left
        adjusted[[1, 3]] -= info.pad_top
        adjusted /= info.scale
        return clip_box(adjusted, info.original_width, info.original_height)

    @staticmethod
    def _project_landmarks(landmarks: np.ndarray, info: PreprocessInfo) -> np.ndarray:
        adjusted = landmarks.copy()
        adjusted[:, 0] -= info.pad_left
        adjusted[:, 1] -= info.pad_top
        adjusted /= info.scale
        adjusted[:, 0] = np.clip(adjusted[:, 0], 0, info.original_width - 1)
        adjusted[:, 1] = np.clip(adjusted[:, 1], 0, info.original_height - 1)
        return adjusted
