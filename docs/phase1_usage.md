# FaceX Phase 1 Usage

Phase 1 is local and checkpoint-driven. It does not download or bundle model weights.

## Required Runtime Inputs

- Verified SCRFD ONNX file.
- Verified legacy AdaFace IR-50 `.ckpt` file.
- SHA-256 hashes for both files.
- Model provenance and license metadata.
- Calibrated recognition and quality thresholds.

## Pipeline Order

1. Load a BGR image.
2. Detect faces with SCRFD.
3. Update ByteTrack immediately with detections.
4. Align tracked faces with five-point similarity transform.
5. Evaluate quality.
6. Run legacy AdaFace preprocessing and inference.
7. Preserve AdaFace model-provided feature norm.
8. L2-normalise the returned feature.
9. Compare compatible embeddings with cosine similarity.
10. Confirm identity over multiple frames with hysteresis.

Biometric embeddings are excluded from dataclass repr output and must never be logged.
