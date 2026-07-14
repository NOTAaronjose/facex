"""SCRFD face detector implementation."""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.detection.base import FaceDetector
from app.core.detection.postprocessing import PreprocessInfo, SCRFDPostprocessor, validate_bgr_frame
from app.core.embedding.model_loader import ModelFileMetadata, validate_model_file
from app.domain.detections import FaceDetection
from app.errors import DetectionError
from app.utils.time import utc_timestamp

_ONNXRUNTIME_DLL_HANDLES: list[Any] = []


def _prepare_onnxruntime_windows_dll_paths() -> None:
    """Add Windows DLL directories needed by ONNX Runtime wheels."""

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if os.name != "nt" or add_dll_directory is None:
        return

    candidate_dirs = [
        Path(sys.executable).resolve().parent,
        Path(sys.base_prefix).resolve(),
    ]
    spec = importlib.util.find_spec("onnxruntime")
    if spec and spec.submodule_search_locations:
        package_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
        candidate_dirs.append(package_dir / "capi")

    seen: set[str] = set()
    for directory in candidate_dirs:
        if not directory.exists():
            continue
        directory_key = str(directory)
        if directory_key in seen:
            continue
        seen.add(directory_key)
        try:
            _ONNXRUNTIME_DLL_HANDLES.append(add_dll_directory(directory_key))
        except OSError:
            continue


@dataclass(frozen=True)
class DetectionConfig:
    """SCRFD detection configuration."""

    detection_threshold: float = 0.5
    minimum_face_width: int = 40
    minimum_face_height: int = 40
    maximum_faces_per_frame: int = 20
    nms_threshold: float = 0.4
    detection_frame_interval: int = 3
    device: str = "cpu"
    batch_size: int = 1
    model_path: str = ""
    model_version: str = ""
    checkpoint_hash: str = ""
    checkpoint_identifier: str = "scrfd_10g_bnkps"
    model_source: str = ""
    model_license: str = ""
    model_license_version: str = ""
    commercial_use_allowed: bool | None = None
    training_dataset: str = ""
    training_dataset_license: str = ""
    input_size: tuple[int, int] = (640, 640)
    require_license_metadata: bool = True

    def __post_init__(self) -> None:
        if self.detection_threshold < 0.0 or self.detection_threshold > 1.0:
            raise ValueError("detection_threshold must be in [0, 1]")
        if self.nms_threshold < 0.0 or self.nms_threshold > 1.0:
            raise ValueError("nms_threshold must be in [0, 1]")
        if self.minimum_face_width <= 0 or self.minimum_face_height <= 0:
            raise ValueError("minimum face dimensions must be positive")
        if self.maximum_faces_per_frame <= 0:
            raise ValueError("maximum_faces_per_frame must be positive")


class SCRFDFaceDetector(FaceDetector):
    """SCRFD ONNX Runtime detector with native five-point landmarks."""

    def __init__(self, config: DetectionConfig) -> None:
        self._config = config
        self._session = self._load_model()
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [output.name for output in self._session.get_outputs()]
        self._validated_hash = self._validate_model_hash()
        self._postprocessor = SCRFDPostprocessor(
            input_size=config.input_size,
            detection_threshold=config.detection_threshold,
            nms_threshold=config.nms_threshold,
            minimum_face_width=config.minimum_face_width,
            minimum_face_height=config.minimum_face_height,
            maximum_faces_per_frame=config.maximum_faces_per_frame,
        )

    def detect(
        self,
        frame: np.ndarray,
        frame_number: int = 0,
        camera_id: str = "",
    ) -> list[FaceDetection]:
        """Detect faces in a single BGR frame."""

        validate_bgr_frame(frame)
        tensor, info = self._preprocess(frame)
        try:
            outputs = self._session.run(self._output_names, {self._input_name: tensor})
        except Exception as exc:  # pragma: no cover - depends on onnxruntime
            raise DetectionError(
                "FACEX-DETECTION-003",
                "SCRFD inference failed",
                retryable=True,
            ) from exc
        return self._postprocessor.decode(
            [np.asarray(output) for output in outputs],
            info,
            frame_number=frame_number,
            camera_id=camera_id,
            timestamp=utc_timestamp(),
        )

    def detect_batch(
        self,
        frames: list[np.ndarray],
        frame_numbers: list[int] | None = None,
        camera_id: str = "",
    ) -> list[list[FaceDetection]]:
        """Detect faces in a batch of frames."""

        if frame_numbers is not None and len(frame_numbers) != len(frames):
            raise ValueError("frame_numbers length must match frames length")
        return [
            self.detect(frame, frame_numbers[index] if frame_numbers else index, camera_id)
            for index, frame in enumerate(frames)
        ]

    def get_model_info(self) -> dict[str, str]:
        """Return detector metadata."""

        return {
            "provider": "scrfd",
            "model_version": self._config.model_version,
            "checkpoint_identifier": self._config.checkpoint_identifier,
            "checkpoint_hash": self._validated_hash,
            "device": self._config.device,
            "model_path": self._config.model_path,
        }

    def warm_up(self) -> None:
        """Run a zero-frame warm-up inference."""

        dummy = np.zeros(
            (self._config.input_size[1], self._config.input_size[0], 3),
            dtype=np.uint8,
        )
        self.detect(dummy, frame_number=0, camera_id="warmup")

    def _load_model(self) -> Any:
        if not self._config.model_path:
            raise DetectionError("FACEX-DETECTION-001", "SCRFD model_path is required")
        if not Path(self._config.model_path).exists():
            raise DetectionError(
                "FACEX-DETECTION-001",
                f"SCRFD model file not found: {self._config.model_path}",
            )
        try:
            _prepare_onnxruntime_windows_dll_paths()
            import onnxruntime as ort
        except ImportError as exc:
            raise DetectionError(
                "FACEX-DETECTION-003",
                "onnxruntime is required for SCRFD detection",
                retryable=False,
            ) from exc
        providers = ["CPUExecutionProvider"]
        if self._config.device.startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        try:
            return ort.InferenceSession(self._config.model_path, providers=providers)
        except Exception as exc:
            raise DetectionError(
                "FACEX-DETECTION-003",
                "Failed to load SCRFD ONNX model",
                retryable=True,
            ) from exc

    def _validate_model_hash(self) -> str:
        metadata = ModelFileMetadata(
            path=self._config.model_path,
            checkpoint_hash=self._config.checkpoint_hash,
            checkpoint_identifier=self._config.checkpoint_identifier,
            model_source=self._config.model_source,
            model_license=self._config.model_license,
            model_license_version=self._config.model_license_version,
            commercial_use_allowed=self._config.commercial_use_allowed,
            training_dataset=self._config.training_dataset,
            training_dataset_license=self._config.training_dataset_license,
            require_license_metadata=self._config.require_license_metadata,
        )
        return validate_model_file(metadata, error_family="detection")

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, PreprocessInfo]:
        input_width, input_height = self._config.input_size
        original_height, original_width = frame.shape[:2]
        scale = min(input_width / original_width, input_height / original_height)
        resized_width = int(round(original_width * scale))
        resized_height = int(round(original_height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((input_height, input_width, 3), dtype=np.uint8)
        pad_left = (input_width - resized_width) // 2
        pad_top = (input_height - resized_height) // 2
        canvas[pad_top : pad_top + resized_height, pad_left : pad_left + resized_width] = resized
        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(input_width, input_height),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        ).astype(np.float32)
        return blob, PreprocessInfo(
            scale=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            input_width=input_width,
            input_height=input_height,
            original_width=original_width,
            original_height=original_height,
        )
