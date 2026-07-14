"""Abstract face-embedder interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.domain.detections import AlignedFaceInput
from app.domain.embeddings import FaceEmbeddingResult


class FaceEmbedder(ABC):
    """Abstract base class for face embedding generation."""

    @abstractmethod
    def embed(self, aligned_face: AlignedFaceInput) -> FaceEmbeddingResult:
        """Generate one L2-normalised identity embedding."""

        raise NotImplementedError

    @abstractmethod
    def embed_batch(self, aligned_faces: list[AlignedFaceInput]) -> list[FaceEmbeddingResult]:
        """Generate embeddings for multiple aligned faces."""

        raise NotImplementedError

    @abstractmethod
    def get_model_info(self) -> dict[str, str]:
        """Return model metadata."""

        raise NotImplementedError

    @abstractmethod
    def warm_up(self) -> None:
        """Run warm-up inference."""

        raise NotImplementedError
