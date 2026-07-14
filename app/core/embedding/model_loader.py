"""Model file validation helpers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.errors import AdaFaceError, DetectionError


@dataclass(frozen=True)
class ModelFileMetadata:
    """Required model provenance and integrity metadata."""

    path: str
    checkpoint_hash: str
    checkpoint_identifier: str
    model_source: str = ""
    model_license: str = ""
    model_license_version: str = ""
    commercial_use_allowed: bool | None = None
    training_dataset: str = ""
    training_dataset_license: str = ""
    require_license_metadata: bool = True

    def validate_common(self) -> None:
        """Validate metadata presence without reading the file."""

        if not self.path:
            raise ValueError("model path is required")
        if not self.checkpoint_hash:
            raise ValueError("checkpoint_hash is required")
        if len(self.checkpoint_hash) != 64:
            raise ValueError("checkpoint_hash must be a SHA-256 hex digest")
        if not self.checkpoint_identifier:
            raise ValueError("checkpoint_identifier is required")
        if self.require_license_metadata:
            missing = [
                name
                for name, value in {
                    "model_source": self.model_source,
                    "model_license": self.model_license,
                    "training_dataset": self.training_dataset,
                    "training_dataset_license": self.training_dataset_license,
                }.items()
                if not value
            ]
            if missing:
                raise ValueError(f"missing model metadata: {', '.join(missing)}")


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hash of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_file(
    metadata: ModelFileMetadata,
    error_family: str,
) -> str:
    """Validate model path, SHA-256 hash and required metadata."""

    try:
        metadata.validate_common()
    except ValueError as exc:
        if error_family == "detection":
            raise DetectionError("FACEX-DETECTION-005", str(exc), retryable=False) from exc
        raise AdaFaceError("FACEX-ADAFACE-006", str(exc), retryable=False) from exc

    path = Path(metadata.path)
    if not path.exists():
        if error_family == "detection":
            raise DetectionError(
                "FACEX-DETECTION-001",
                f"SCRFD model file not found: {path}",
                retryable=False,
            )
        raise AdaFaceError(
            "FACEX-ADAFACE-001",
            f"AdaFace checkpoint file not found: {path}",
            retryable=False,
        )
    actual_hash = sha256_file(path)
    if actual_hash.lower() != metadata.checkpoint_hash.lower():
        if error_family == "detection":
            raise DetectionError(
                "FACEX-DETECTION-002",
                "SCRFD model hash mismatch",
                retryable=False,
                details={"expected": metadata.checkpoint_hash, "actual": actual_hash},
            )
        raise AdaFaceError(
            "FACEX-ADAFACE-002",
            "AdaFace checkpoint hash mismatch",
            retryable=False,
            details={"expected": metadata.checkpoint_hash, "actual": actual_hash},
        )
    return actual_hash
