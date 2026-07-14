"""Structured FaceX errors."""

from __future__ import annotations


class FaceXError(Exception):
    """Base exception for all FaceX errors."""

    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
        details: dict[str, object] | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details or {}
        super().__init__(f"[{code}] {message}")


class CameraError(FaceXError):
    """Camera-related errors."""


class DetectionError(FaceXError):
    """Face-detection errors."""


class AlignmentError(FaceXError):
    """Face-alignment errors."""


class AdaFaceError(FaceXError):
    """AdaFace model or adapter errors."""


class EmbeddingError(FaceXError):
    """Embedding validation errors."""


class TrackingError(FaceXError):
    """Tracking errors."""


class RecognitionError(FaceXError):
    """Recognition and identity-matching errors."""


class EnrollmentError(FaceXError):
    """Enrollment workflow errors."""


class ConfigurationError(FaceXError):
    """Invalid runtime configuration."""


class AuthenticationError(FaceXError):
    """Authentication and authorization errors."""
