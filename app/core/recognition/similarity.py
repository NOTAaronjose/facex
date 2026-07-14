"""Embedding similarity helpers."""

from __future__ import annotations

import numpy as np


def l2_normalise(embedding: np.ndarray) -> np.ndarray:
    """L2-normalise an embedding vector."""

    vector = np.asarray(embedding, dtype=np.float32)
    if vector.ndim != 1:
        raise ValueError("embedding must be a one-dimensional vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding contains non-finite values")
    norm = float(np.linalg.norm(vector))
    if norm <= 0.0:
        raise ValueError("Cannot normalise zero vector")
    return (vector / norm).astype(np.float32)


def is_l2_normalised(embedding: np.ndarray, atol: float = 1e-4) -> bool:
    """Return whether an embedding has unit L2 norm."""

    if embedding.size == 0 or not np.all(np.isfinite(embedding)):
        return False
    return bool(np.isclose(np.linalg.norm(embedding), 1.0, atol=atol))


def cosine_similarity(
    query_embedding: np.ndarray,
    reference_embedding: np.ndarray,
) -> float:
    """Cosine similarity between two L2-normalised embeddings."""

    if query_embedding.shape != reference_embedding.shape:
        raise ValueError("embedding dimensions do not match")
    if not is_l2_normalised(query_embedding) or not is_l2_normalised(reference_embedding):
        raise ValueError("cosine_similarity requires L2-normalised embeddings")
    return float(np.dot(query_embedding, reference_embedding))
