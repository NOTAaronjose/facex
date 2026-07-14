# FaceX Phase 1

FaceX Phase 1 implements the Revision 1.1 core pipeline:

1. SCRFD face detection with ONNX Runtime.
2. ByteTrack-style tracking immediately after detection.
3. Five-point BGR face alignment to 112x112.
4. Face-quality assessment.
5. Legacy AdaFace IR-50 checkpoint loading and preprocessing.
6. Model-provided feature norm preservation.
7. L2-normalised embeddings and cosine-similarity matching.
8. Local image enrollment and recognition with multi-frame identity confirmation.

This project is for lawful, authorised, consent-based biometric use only. It must not be used for covert surveillance, mass public identification, or unrestricted biometric searching.

## Model Files

Model checkpoints are not downloaded by this repository.

Place approved model files in:

- `models/scrfd/scrfd_10g_bnkps.onnx`
- `models/adaface/adaface_ir50_ms1mv2.ckpt`

Then set the corresponding SHA-256 hashes and metadata in `.env`. Startup fails closed if a configured model file is missing, hash-mismatched, or missing required metadata.

Recognition thresholds are intentionally unset by default. Calibrate them with representative deployment data before enabling matching.

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

## Tests

```powershell
python -m pytest
python -m ruff check .
python -m mypy app
```

The unit tests use deterministic fakes where external checkpoints are unavailable. They do not generate or log biometric embeddings.

## Phase 1 Usage

The local services are composable from Python:

```python
from app.core.alignment.face_aligner import FaceAligner
from app.core.quality.quality_evaluator import FaceQualityEvaluator, QualityConfig
from app.core.recognition.identity_matcher import IdentityMatcher, MatchThresholds
from app.core.recognition.similarity import InMemoryEmbeddingStore
from app.core.tracking.bytetrack_tracker import ByteTrackFaceTracker
from app.services.enrollment_service import EnrollmentConfig, LocalEnrollmentService
from app.services.local_recognition_service import LocalImageRecognitionService
```

Provide concrete `SCRFDFaceDetector` and `AdaFaceEmbedder` instances after placing verified checkpoints and setting calibrated thresholds.

FastAPI and Streamlit entry points are included for the Phase 1 prototype, but they require their optional dependencies and configured models to run.

## Streamlit Prototype

Use the Python 3.12 environment for model inference:

```powershell
.\.venv312\Scripts\python.exe -m streamlit run frontend\streamlit_prototype\app.py
```

The prototype supports:

- Image enrollment with a consent reference.
- A local labeled prototype database at `data/prototype/facex_prototype.sqlite`.
- Video upload with annotated recognition output.

Recognition thresholds are intentionally entered in the sidebar so deployment-specific calibration remains explicit.

## Streamlit Cloud

Streamlit Cloud can launch the prototype from:

- Repository branch: `main`
- Main file path: `frontend/streamlit_prototype/app.py`
- Python runtime: `python-3.12`

Do not commit `.env`, local uploads, SQLite prototype data, SCRFD ONNX files, or AdaFace
checkpoints. The cloud app will show the interface, but enrollment and recognition require
approved model checkpoints to be provisioned separately with matching environment metadata
and hashes. This keeps the non-commercial model licensing and biometric data constraints
explicit instead of silently bundling model files into GitHub.
