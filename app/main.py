"""FastAPI entry point for FaceX Phase 1."""

from __future__ import annotations

from app.config import FaceXSettings


def create_app() -> object:
    """Create the FastAPI app.

    FastAPI is an optional runtime dependency in this workspace. Import it only
    when the server is actually created.
    """

    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise RuntimeError("fastapi is required to run the FaceX API") from exc
    settings = FaceXSettings()
    settings.validate()
    app = FastAPI(title=settings.APP_NAME, version="0.1.0")

    @app.get("/api/v1/health")
    def health() -> dict[str, object]:
        return {
            "status": "degraded",
            "checks": {
                "database": "not_configured_phase_1",
                "redis": "not_configured_phase_1",
                "scrfd_model": "requires_configured_checkpoint",
                "adaface_model": "requires_configured_checkpoint",
            },
            "version": "0.1.0",
        }

    @app.get("/api/v1/model-info")
    def model_info() -> dict[str, object]:
        return {
            "detector": {
                "provider": settings.FACE_DETECTOR_PROVIDER,
                "model_version": settings.SCRFD_MODEL_VERSION,
                "device": settings.SCRFD_DEVICE,
            },
            "recogniser": {
                "provider": settings.FACE_RECOGNITION_PROVIDER,
                "implementation": settings.ADAFACE_IMPLEMENTATION,
                "backbone": settings.ADAFACE_BACKBONE,
                "model_version": settings.ADAFACE_MODEL_VERSION,
                "embedding_dimension": settings.ADAFACE_EMBEDDING_DIMENSION,
                "preprocessing_version": settings.ADAFACE_PREPROCESSING_VERSION,
                "alignment_version": settings.ADAFACE_ALIGNMENT_VERSION,
                "device": settings.ADAFACE_DEVICE,
            },
        }

    return app


try:
    app = create_app()
except RuntimeError:
    app = None
