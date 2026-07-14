"""Embedding domain models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from app.utils.time import ensure_utc


def _empty_embedding() -> np.ndarray:
    return np.array([], dtype=np.float32)


@dataclass
class FaceEmbeddingResult:
    """Result of face embedding generation.

    The embedding vector is excluded from repr to avoid leaking biometric data
    through logs.
    """

    embedding: np.ndarray = field(default_factory=_empty_embedding, repr=False)
    feature_norm: float = 0.0
    model_family: str = ""
    model_name: str = ""
    model_version: str = ""
    checkpoint_identifier: str = ""
    checkpoint_hash: str = ""
    embedding_dimension: int = 0
    preprocessing_version: str = ""
    alignment_version: str = ""
    is_valid: bool = True
    error_message: str | None = None

    @property
    def is_normalised(self) -> bool:
        """Check whether the embedding is approximately L2-normalised."""

        if self.embedding.size == 0:
            return False
        norm = float(np.linalg.norm(self.embedding))
        return abs(norm - 1.0) < 1e-5

    def compatible_key(self) -> tuple[str, str, str, int, str, str]:
        """Return the fields that define embedding-space compatibility."""

        return (
            self.model_family,
            self.model_version,
            self.checkpoint_identifier,
            self.embedding_dimension,
            self.preprocessing_version,
            self.alignment_version,
        )


@dataclass
class EmbeddingRecord:
    """A stored face embedding with complete version metadata."""

    embedding_id: str = ""
    person_id: str = ""
    embedding_vector: np.ndarray | None = field(default=None, repr=False)
    embedding_dimension: int = 512
    model_family: str = "adaface"
    model_name: str = "AdaFace IR-50"
    backbone: str = "ir50"
    model_version: str = ""
    checkpoint_identifier: str = "adaface_ir50_ms1mv2"
    checkpoint_hash: str = ""
    model_source: str = ""
    model_license: str = ""
    model_license_version: str = ""
    commercial_use_allowed: bool | None = None
    training_dataset: str = ""
    training_dataset_license: str = ""
    downloaded_at: datetime | None = None
    preprocessing_version: str = "legacy-adaface-bgr-112-v2"
    alignment_version: str = "five-point-alignment-v1"
    quality_score: float = 0.0
    feature_norm: float = 0.0
    pose_label: str | None = None
    source_reference: str | None = None
    created_at: datetime | None = None
    is_active: bool = True
    disabled_at: datetime | None = None
    is_centroid: bool = False
    migration_status: str | None = None

    def __post_init__(self) -> None:
        self.downloaded_at = ensure_utc(self.downloaded_at)
        self.created_at = ensure_utc(self.created_at)
        self.disabled_at = ensure_utc(self.disabled_at)
        if self.embedding_vector is not None:
            vector = np.asarray(self.embedding_vector, dtype=np.float32)
            if vector.shape != (self.embedding_dimension,):
                raise ValueError(
                    f"Expected embedding dimension {self.embedding_dimension}, got {vector.shape}"
                )
            self.embedding_vector = vector

    @classmethod
    def from_result(
        cls,
        result: FaceEmbeddingResult,
        person_id: str,
        embedding_id: str,
        quality_score: float,
        backbone: str = "ir50",
        is_centroid: bool = False,
        source_reference: str | None = None,
    ) -> EmbeddingRecord:
        """Create a stored embedding record from an embedder result."""

        return cls(
            embedding_id=embedding_id,
            person_id=person_id,
            embedding_vector=result.embedding.copy(),
            embedding_dimension=result.embedding_dimension,
            model_family=result.model_family,
            model_name=result.model_name,
            backbone=backbone,
            model_version=result.model_version,
            checkpoint_identifier=result.checkpoint_identifier,
            checkpoint_hash=result.checkpoint_hash,
            preprocessing_version=result.preprocessing_version,
            alignment_version=result.alignment_version,
            quality_score=quality_score,
            feature_norm=result.feature_norm,
            source_reference=source_reference,
            is_centroid=is_centroid,
        )
