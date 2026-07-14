"""Typed FaceX configuration.

The Revision 1.1 recognition thresholds intentionally default to None. Code
that performs thresholded recognition must require calibrated values before it
can run.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import environ, getenv
from pathlib import Path

from app.errors import ConfigurationError


def _load_dotenv(path: str = ".env") -> None:
    """Load simple KEY=VALUE entries from .env without overriding the process."""

    dotenv_path = Path(path)
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in environ:
            environ[key] = value


_load_dotenv()


def _optional_float(name: str) -> float | None:
    value = getenv(name)
    if value in {None, ""}:
        return None
    return float(value)


def _optional_int(name: str) -> int | None:
    value = getenv(name)
    if value in {None, ""}:
        return None
    return int(value)


def _optional_bool(name: str) -> bool | None:
    value = getenv(name)
    if value in {None, ""}:
        return None
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _bool(name: str, default: bool) -> bool:
    value = getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class FaceXSettings:
    """Runtime settings for FaceX Phase 1."""

    APP_NAME: str = getenv("APP_NAME", "FaceX")
    APP_ENV: str = getenv("APP_ENV", "development")
    LOG_LEVEL: str = getenv("LOG_LEVEL", "INFO")
    DEBUG: bool = _bool("DEBUG", False)

    DATABASE_URL: str = getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://facex:facex@localhost:5432/facex",
    )
    REDIS_URL: str = getenv("REDIS_URL", "redis://localhost:6379/0")

    FACE_DETECTOR_PROVIDER: str = getenv("FACE_DETECTOR_PROVIDER", "scrfd")
    SCRFD_MODEL_PATH: str = getenv("SCRFD_MODEL_PATH", "models/scrfd/scrfd_10g_bnkps.onnx")
    SCRFD_MODEL_VERSION: str = getenv("SCRFD_MODEL_VERSION", "")
    SCRFD_CHECKPOINT_HASH: str = getenv("SCRFD_CHECKPOINT_HASH", "")
    SCRFD_MODEL_SOURCE: str = getenv("SCRFD_MODEL_SOURCE", "")
    SCRFD_MODEL_LICENSE: str = getenv("SCRFD_MODEL_LICENSE", "")
    SCRFD_MODEL_LICENSE_VERSION: str = getenv("SCRFD_MODEL_LICENSE_VERSION", "")
    SCRFD_COMMERCIAL_USE_ALLOWED: bool | None = _optional_bool("SCRFD_COMMERCIAL_USE_ALLOWED")
    SCRFD_TRAINING_DATASET: str = getenv("SCRFD_TRAINING_DATASET", "")
    SCRFD_TRAINING_DATASET_LICENSE: str = getenv("SCRFD_TRAINING_DATASET_LICENSE", "")
    SCRFD_DEVICE: str = getenv("SCRFD_DEVICE", "cpu")
    SCRFD_DETECTION_THRESHOLD: float = float(getenv("SCRFD_DETECTION_THRESHOLD", "0.5"))
    SCRFD_NMS_THRESHOLD: float = float(getenv("SCRFD_NMS_THRESHOLD", "0.4"))
    MINIMUM_FACE_WIDTH: int = int(getenv("MINIMUM_FACE_WIDTH", "40"))
    MINIMUM_FACE_HEIGHT: int = int(getenv("MINIMUM_FACE_HEIGHT", "40"))
    MAXIMUM_FACES_PER_FRAME: int = int(getenv("MAXIMUM_FACES_PER_FRAME", "20"))
    DETECTION_FRAME_INTERVAL: int = int(getenv("DETECTION_FRAME_INTERVAL", "3"))

    FACE_RECOGNITION_PROVIDER: str = getenv("FACE_RECOGNITION_PROVIDER", "adaface")
    ADAFACE_IMPLEMENTATION: str = getenv("ADAFACE_IMPLEMENTATION", "legacy-adaface-pytorch")
    ADAFACE_BACKBONE: str = getenv("ADAFACE_BACKBONE", "ir50")
    ADAFACE_CHECKPOINT_PATH: str = getenv(
        "ADAFACE_CHECKPOINT_PATH",
        "models/adaface/adaface_ir50_ms1mv2.ckpt",
    )
    ADAFACE_CHECKPOINT_HASH: str = getenv("ADAFACE_CHECKPOINT_HASH", "")
    ADAFACE_MODEL_VERSION: str = getenv("ADAFACE_MODEL_VERSION", "")
    ADAFACE_MODEL_SOURCE: str = getenv("ADAFACE_MODEL_SOURCE", "")
    ADAFACE_MODEL_LICENSE: str = getenv("ADAFACE_MODEL_LICENSE", "")
    ADAFACE_MODEL_LICENSE_VERSION: str = getenv("ADAFACE_MODEL_LICENSE_VERSION", "")
    ADAFACE_COMMERCIAL_USE_ALLOWED: bool | None = _optional_bool(
        "ADAFACE_COMMERCIAL_USE_ALLOWED"
    )
    ADAFACE_TRAINING_DATASET: str = getenv("ADAFACE_TRAINING_DATASET", "")
    ADAFACE_TRAINING_DATASET_LICENSE: str = getenv("ADAFACE_TRAINING_DATASET_LICENSE", "")
    ADAFACE_DEVICE: str = getenv("ADAFACE_DEVICE", "cpu")
    ADAFACE_BATCH_SIZE: int = int(getenv("ADAFACE_BATCH_SIZE", "16"))
    ADAFACE_INPUT_SIZE: int = int(getenv("ADAFACE_INPUT_SIZE", "112"))
    ADAFACE_EMBEDDING_DIMENSION: int = int(getenv("ADAFACE_EMBEDDING_DIMENSION", "512"))
    ADAFACE_INPUT_COLOUR_SPACE: str = getenv("ADAFACE_INPUT_COLOUR_SPACE", "BGR")
    ADAFACE_NORMALISATION_MEAN: float = float(getenv("ADAFACE_NORMALISATION_MEAN", "127.5"))
    ADAFACE_NORMALISATION_STD: float = float(getenv("ADAFACE_NORMALISATION_STD", "127.5"))
    ADAFACE_PREPROCESSING_VERSION: str = getenv(
        "ADAFACE_PREPROCESSING_VERSION",
        "legacy-adaface-bgr-112-v2",
    )
    ADAFACE_ALIGNMENT_VERSION: str = getenv(
        "ADAFACE_ALIGNMENT_VERSION",
        "five-point-alignment-v1",
    )

    ADAFACE_MATCH_THRESHOLD: float | None = _optional_float("ADAFACE_MATCH_THRESHOLD")
    ADAFACE_REJECTION_THRESHOLD: float | None = _optional_float("ADAFACE_REJECTION_THRESHOLD")
    ADAFACE_AMBIGUITY_MARGIN: float | None = _optional_float("ADAFACE_AMBIGUITY_MARGIN")
    ADAFACE_MIN_FEATURE_NORM: float | None = _optional_float("ADAFACE_MIN_FEATURE_NORM")
    MINIMUM_FACE_QUALITY: float | None = _optional_float("MINIMUM_FACE_QUALITY")

    MINIMUM_CONFIRMATION_FRAMES: int = int(getenv("MINIMUM_CONFIRMATION_FRAMES", "3"))
    CONFIRMATION_WINDOW_FRAMES: int = int(getenv("CONFIRMATION_WINDOW_FRAMES", "10"))
    MAXIMUM_CONFLICTING_FRAMES: int = int(getenv("MAXIMUM_CONFLICTING_FRAMES", "5"))
    IDENTITY_REPLACEMENT_MIN_FRAMES: int = int(getenv("IDENTITY_REPLACEMENT_MIN_FRAMES", "3"))
    IDENTITY_REPLACEMENT_SIMILARITY_THRESHOLD: float | None = _optional_float(
        "IDENTITY_REPLACEMENT_SIMILARITY_THRESHOLD"
    )
    RECOGNITION_COOLDOWN_FRAMES: int = int(getenv("RECOGNITION_COOLDOWN_FRAMES", "10"))

    TRACKER_TYPE: str = getenv("TRACKER_TYPE", "bytetrack")
    TRACK_TIMEOUT_SECONDS: float = float(getenv("TRACK_TIMEOUT_SECONDS", "5.0"))
    RECENT_TRACK_CACHE_SECONDS: float = float(getenv("RECENT_TRACK_CACHE_SECONDS", "300.0"))

    STORE_UNKNOWN_EMBEDDINGS: bool = _bool("STORE_UNKNOWN_EMBEDDINGS", False)
    STORE_UNKNOWN_SNAPSHOTS: bool = _bool("STORE_UNKNOWN_SNAPSHOTS", False)
    UNKNOWN_RETENTION_SECONDS: int = int(getenv("UNKNOWN_RETENTION_SECONDS", "0"))

    STORE_EVENT_SNAPSHOTS: bool = _bool("STORE_EVENT_SNAPSHOTS", False)
    EVENT_RETENTION_DAYS: int | None = _optional_int("EVENT_RETENTION_DAYS")
    ENROLLMENT_IMAGE_RETENTION_DAYS: int | None = _optional_int(
        "ENROLLMENT_IMAGE_RETENTION_DAYS"
    )

    JWT_SECRET: str = getenv("JWT_SECRET", "")
    JWT_ALGORITHM: str = getenv("JWT_ALGORITHM", "HS256")
    JWT_EXPIRY_MINUTES: int = int(getenv("JWT_EXPIRY_MINUTES", "60"))
    ENCRYPTION_KEY: str = getenv("ENCRYPTION_KEY", "")
    API_RATE_LIMIT: int = int(getenv("API_RATE_LIMIT", "100"))

    VECTOR_TOP_K: int = int(getenv("VECTOR_TOP_K", "10"))
    HNSW_EF_SEARCH: int = int(getenv("HNSW_EF_SEARCH", "40"))

    def validate(self) -> None:
        """Validate stable, non-calibration settings."""

        if self.APP_ENV not in {"development", "staging", "production"}:
            raise ConfigurationError(
                "FACEX-CONFIG-001",
                "APP_ENV must be development, staging, or production",
            )
        if self.ADAFACE_IMPLEMENTATION != "legacy-adaface-pytorch":
            raise ConfigurationError(
                "FACEX-CONFIG-002",
                "Phase 1 pins the legacy AdaFace PyTorch checkpoint adapter",
            )
        if self.ADAFACE_INPUT_COLOUR_SPACE != "BGR":
            raise ConfigurationError(
                "FACEX-CONFIG-003",
                "Legacy AdaFace adapter requires BGR aligned crops",
            )
