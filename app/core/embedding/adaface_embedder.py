"""Legacy AdaFace checkpoint adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.core.embedding.adaface_preprocessor import AdaFacePreprocessor
from app.core.embedding.base import FaceEmbedder
from app.core.embedding.model_loader import ModelFileMetadata, validate_model_file
from app.domain.detections import AlignedFaceInput
from app.domain.embeddings import FaceEmbeddingResult
from app.errors import AdaFaceError


@dataclass(frozen=True)
class AdaFaceConfig:
    """Legacy AdaFace IR-50 configuration."""

    checkpoint_path: str
    checkpoint_hash: str
    model_version: str
    checkpoint_identifier: str = "adaface_ir50_ms1mv2"
    backbone: str = "ir50"
    device: str = "cpu"
    embedding_dimension: int = 512
    alignment_version: str = "five-point-alignment-v1"
    model_source: str = ""
    model_license: str = ""
    model_license_version: str = ""
    commercial_use_allowed: bool | None = None
    training_dataset: str = ""
    training_dataset_license: str = ""
    require_license_metadata: bool = True
    validate_model_file: bool = True


class AdaFaceEmbedder(FaceEmbedder):
    """Legacy AdaFace checkpoint adapter.

    This class never accepts RGB or CVLFace/Hugging Face contracts. It expects
    typed BGR aligned inputs and a model whose forward pass returns
    (feature, feature_norm).
    """

    MODEL_FAMILY = "adaface"
    IMPLEMENTATION = "legacy-adaface-pytorch"

    def __init__(self, config: AdaFaceConfig, model: Any | None = None) -> None:
        self._config = config
        self._preprocessor = AdaFacePreprocessor(device=config.device)
        self._torch = self._import_torch()
        self._device = self._torch.device(config.device)
        if model is not None:
            self._model = model.to(self._device) if hasattr(model, "to") else model
            self._validated_hash = config.checkpoint_hash
        else:
            self._validated_hash = self._validate_model_hash()
            self._model = self._load_legacy_model(config)
        self._model.eval()

    def embed(self, aligned_face: AlignedFaceInput) -> FaceEmbeddingResult:
        """Generate one L2-normalised embedding."""

        tensor = self._preprocessor.preprocess_single(aligned_face)
        embeddings, feature_norms = self._run_model(tensor)
        return self._build_result(embeddings[0], feature_norms[0])

    def embed_batch(self, aligned_faces: list[AlignedFaceInput]) -> list[FaceEmbeddingResult]:
        """Generate embeddings for a batch of aligned faces."""

        if not aligned_faces:
            return []
        tensor = self._preprocessor.preprocess_batch(aligned_faces)
        embeddings, feature_norms = self._run_model(tensor)
        return [
            self._build_result(embedding, feature_norm)
            for embedding, feature_norm in zip(embeddings, feature_norms, strict=True)
        ]

    def get_model_info(self) -> dict[str, str]:
        """Return model metadata."""

        return {
            "provider": "adaface",
            "implementation": self.IMPLEMENTATION,
            "backbone": self._config.backbone,
            "model_version": self._config.model_version,
            "checkpoint_identifier": self._config.checkpoint_identifier,
            "checkpoint_hash": self._validated_hash,
            "embedding_dimension": str(self._config.embedding_dimension),
            "preprocessing_version": self._preprocessor.VERSION,
            "alignment_version": self._config.alignment_version,
            "device": self._config.device,
        }

    def warm_up(self) -> None:
        """Run warm-up inference with a non-uniform synthetic aligned face."""

        image = np.zeros((112, 112, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(112, dtype=np.uint8)[:, None]
        image[:, :, 1] = np.arange(112, dtype=np.uint8)[None, :]
        image[:, :, 2] = 127
        from app.domain.common import ColourSpace

        self.embed(
            AlignedFaceInput(
                image=image,
                colour_space=ColourSpace.BGR,
                alignment_version=self._config.alignment_version,
            )
        )

    def _run_model(self, tensor: Any) -> tuple[Any, Any]:
        with self._torch.inference_mode():
            output = self._model(tensor)
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise AdaFaceError(
                "FACEX-ADAFACE-OUTPUT-001",
                "Legacy AdaFace adapter expected (feature, feature_norm)",
                retryable=False,
            )
        features, feature_norms = output[0], output[1]
        if features.ndim != 2:
            raise AdaFaceError(
                "FACEX-ADAFACE-OUTPUT-002",
                f"Expected feature matrix [N,D], got {tuple(features.shape)}",
                retryable=False,
            )
        feature_norms = feature_norms.reshape(-1)
        if feature_norms.shape[0] != features.shape[0]:
            raise AdaFaceError(
                "FACEX-ADAFACE-OUTPUT-003",
                "Feature-norm batch size does not match feature batch",
                retryable=False,
            )
        normalised = self._torch.nn.functional.normalize(features.float(), p=2, dim=1)
        return normalised, feature_norms.float()

    def _build_result(
        self,
        embedding_tensor: Any,
        feature_norm_tensor: Any,
    ) -> FaceEmbeddingResult:
        embedding = embedding_tensor.detach().cpu().numpy().astype(np.float32)
        feature_norm = float(feature_norm_tensor.detach().cpu().item())
        if not np.all(np.isfinite(embedding)):
            return FaceEmbeddingResult(
                is_valid=False,
                error_message="Non-finite values in embedding",
            )
        if not np.isfinite(feature_norm) or feature_norm <= 0:
            return FaceEmbeddingResult(
                is_valid=False,
                error_message="Invalid model-provided feature norm",
            )
        if embedding.shape != (self._config.embedding_dimension,):
            return FaceEmbeddingResult(
                is_valid=False,
                error_message=(
                    f"Expected {self._config.embedding_dimension} dimensions, got {embedding.shape}"
                ),
            )
        if not np.isclose(np.linalg.norm(embedding), 1.0, atol=1e-4):
            return FaceEmbeddingResult(
                is_valid=False,
                error_message="Embedding is not L2-normalised",
            )
        return FaceEmbeddingResult(
            embedding=embedding,
            feature_norm=feature_norm,
            model_family=self.MODEL_FAMILY,
            model_name=f"AdaFace {self._config.backbone.upper()}",
            model_version=self._config.model_version,
            checkpoint_identifier=self._config.checkpoint_identifier,
            checkpoint_hash=self._validated_hash,
            embedding_dimension=embedding.shape[0],
            preprocessing_version=self._preprocessor.VERSION,
            alignment_version=self._config.alignment_version,
            is_valid=True,
        )

    def _validate_model_hash(self) -> str:
        if not self._config.validate_model_file:
            return self._config.checkpoint_hash
        metadata = ModelFileMetadata(
            path=self._config.checkpoint_path,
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
        return validate_model_file(metadata, error_family="adaface")

    def _load_legacy_model(self, config: AdaFaceConfig) -> Any:
        if not Path(config.checkpoint_path).exists():
            raise AdaFaceError(
                "FACEX-ADAFACE-001",
                f"AdaFace checkpoint file not found: {config.checkpoint_path}",
                retryable=False,
            )
        try:
            from app.core.embedding.adaface_ir50 import BACKBONES
        except ImportError as exc:  # pragma: no cover - PyTorch-specific
            raise AdaFaceError(
                "FACEX-ADAFACE-003",
                "Failed to import AdaFace IR backbone",
                retryable=True,
            ) from exc
        if config.backbone not in BACKBONES:
            raise AdaFaceError(
                "FACEX-ADAFACE-003",
                f"Unsupported AdaFace backbone: {config.backbone}",
                retryable=False,
            )
        model = BACKBONES[config.backbone](num_features=config.embedding_dimension).to(self._device)
        try:
            checkpoint = self._torch.load(
                config.checkpoint_path,
                map_location=self._device,
                weights_only=False,
            )
            state_dict = self._extract_state_dict(checkpoint)
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise AdaFaceError(
                "FACEX-ADAFACE-003",
                "Failed to load legacy AdaFace checkpoint",
                retryable=True,
            ) from exc
        return model

    @staticmethod
    def _extract_state_dict(checkpoint: object) -> dict[str, object]:
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "net_state_dict"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    checkpoint = value
                    break
        if not isinstance(checkpoint, dict):
            raise TypeError("Checkpoint must contain a state dict")
        cleaned: dict[str, object] = {}
        prefixes = ("module.", "model.", "backbone.", "net.")
        for raw_key, value in checkpoint.items():
            key = str(raw_key)
            changed = True
            while changed:
                changed = False
                for prefix in prefixes:
                    if key.startswith(prefix):
                        key = key[len(prefix) :]
                        changed = True
            if key.startswith("head."):
                continue
            cleaned[key] = value
        return cleaned

    @staticmethod
    def _import_torch() -> Any:
        try:
            import torch
        except ImportError as exc:
            raise AdaFaceError(
                "FACEX-ADAFACE-003",
                "torch is required for AdaFace inference",
                retryable=False,
            ) from exc
        return torch
