"""Embedding validation and compatibility checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.embeddings import EmbeddingRecord, FaceEmbeddingResult


@dataclass(frozen=True)
class EmbeddingValidationResult:
    """Validation result for an embedding."""

    is_valid: bool
    errors: tuple[str, ...] = ()


class EmbeddingValidator:
    """Validate embedding integrity before storage or comparison."""

    def __init__(self, expected_dimension: int = 512, norm_atol: float = 1e-4) -> None:
        self._expected_dimension = expected_dimension
        self._norm_atol = norm_atol

    def validate(self, result: FaceEmbeddingResult) -> EmbeddingValidationResult:
        """Validate a FaceEmbeddingResult."""

        errors: list[str] = []
        if not result.is_valid:
            errors.append(result.error_message or "embedding result marked invalid")
        if result.embedding.shape != (self._expected_dimension,):
            errors.append(
                f"expected dimension {self._expected_dimension}, got {result.embedding.shape}"
            )
        if not np.all(np.isfinite(result.embedding)):
            errors.append("embedding contains non-finite values")
        if not np.isfinite(result.feature_norm) or result.feature_norm <= 0:
            errors.append("model-provided feature norm is invalid")
        if result.embedding.size and not np.isclose(
            np.linalg.norm(result.embedding),
            1.0,
            atol=self._norm_atol,
        ):
            errors.append("embedding is not L2-normalised")
        for field_name in (
            "model_family",
            "model_version",
            "checkpoint_identifier",
            "preprocessing_version",
            "alignment_version",
        ):
            if not getattr(result, field_name):
                errors.append(f"{field_name} is required")
        return EmbeddingValidationResult(is_valid=not errors, errors=tuple(errors))

    @staticmethod
    def validate_compatibility(
        query: FaceEmbeddingResult,
        reference: EmbeddingRecord,
    ) -> EmbeddingValidationResult:
        """Validate that two embeddings belong to the same embedding space."""

        errors: list[str] = []
        checks = {
            "model_family": (query.model_family, reference.model_family),
            "model_version": (query.model_version, reference.model_version),
            "checkpoint_identifier": (
                query.checkpoint_identifier,
                reference.checkpoint_identifier,
            ),
            "embedding_dimension": (
                query.embedding_dimension,
                reference.embedding_dimension,
            ),
            "preprocessing_version": (
                query.preprocessing_version,
                reference.preprocessing_version,
            ),
            "alignment_version": (query.alignment_version, reference.alignment_version),
        }
        for name, (left, right) in checks.items():
            if left != right:
                errors.append(f"{name} mismatch: {left!r} != {right!r}")
        return EmbeddingValidationResult(is_valid=not errors, errors=tuple(errors))
