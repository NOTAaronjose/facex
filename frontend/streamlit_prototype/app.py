"""Streamlit prototype entry point for FaceX Phase 1."""

# ruff: noqa: E402

from __future__ import annotations

import importlib
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
root_string = str(ROOT)
script_dir_string = str(SCRIPT_DIR)
sys.path = [
    root_string,
    *[
        entry
        for entry in sys.path
        if str(Path(entry or ".").resolve()) not in {root_string, script_dir_string}
    ],
]
shadowed_app = sys.modules.get("app")
if shadowed_app is not None:
    shadowed_path = getattr(shadowed_app, "__file__", None)
    if not hasattr(shadowed_app, "__path__") or (
        shadowed_path and Path(shadowed_path).resolve() == Path(__file__).resolve()
    ):
        del sys.modules["app"]

import cv2
import numpy as np
import streamlit as st

from app.config import FaceXSettings
from app.core.alignment.face_aligner import FaceAligner
from app.core.detection.scrfd_detector import DetectionConfig, SCRFDFaceDetector
from app.core.embedding.adaface_embedder import AdaFaceConfig, AdaFaceEmbedder
from app.core.quality.quality_evaluator import FaceQualityEvaluator, QualityConfig
from app.core.recognition.identity_matcher import IdentityMatcher, MatchThresholds
from app.core.temporal.identity_manager import TemporalConfig, TemporalIdentityManager
from app.core.tracking.bytetrack_tracker import ByteTrackFaceTracker
from app.domain.enrollment import EnrollmentStatus
from app.domain.events import PipelineResult
from app.services.enrollment_service import EnrollmentConfig, LocalEnrollmentService
from app.services.local_recognition_service import LocalImageRecognitionService

prototype_database_module = importlib.reload(
    importlib.import_module("app.services.prototype_database")
)
PrototypeFaceDatabase = prototype_database_module.PrototypeFaceDatabase

DATABASE_PATH = ROOT / "data" / "prototype" / "facex_prototype.sqlite"
UPLOAD_DIR = ROOT / ".tmp" / "streamlit_uploads"
VIDEO_DIR = ROOT / ".tmp" / "streamlit_videos"


@dataclass(frozen=True)
class PrototypeThresholds:
    """User-entered prototype calibration values."""

    match_threshold: float
    ambiguity_margin: float
    minimum_face_quality: float
    identity_replacement_similarity_threshold: float
    minimum_feature_norm: float | None
    enrollment_pairwise_similarity: float | None


def main() -> None:
    """Run the Streamlit prototype."""

    st.set_page_config(page_title="FaceX Phase 1", layout="wide")
    st.title("FaceX Phase 1")

    settings = FaceXSettings()
    database = PrototypeFaceDatabase(DATABASE_PATH)
    thresholds = _threshold_sidebar(st, settings)
    _model_status(st, settings)

    enroll_tab, people_tab, video_tab = st.tabs(["Enroll", "People", "Video"])
    with enroll_tab:
        _render_enrollment(st, settings, database, thresholds)
    with people_tab:
        _render_people(st, database)
    with video_tab:
        _render_video_recognition(st, settings, database, thresholds)


def _threshold_sidebar(st: Any, settings: FaceXSettings) -> PrototypeThresholds | None:
    st.sidebar.header("Calibration")
    match_text = st.sidebar.text_input(
        "Match threshold",
        value=_optional_number_text(settings.ADAFACE_MATCH_THRESHOLD),
    )
    margin_text = st.sidebar.text_input(
        "Ambiguity margin",
        value=_optional_number_text(settings.ADAFACE_AMBIGUITY_MARGIN),
    )
    quality_text = st.sidebar.text_input(
        "Minimum face quality",
        value=_optional_number_text(settings.MINIMUM_FACE_QUALITY),
    )
    replacement_text = st.sidebar.text_input(
        "Replacement similarity",
        value=_optional_number_text(settings.IDENTITY_REPLACEMENT_SIMILARITY_THRESHOLD),
    )
    feature_norm_text = st.sidebar.text_input(
        "Minimum feature norm",
        value=_optional_number_text(settings.ADAFACE_MIN_FEATURE_NORM),
    )
    enrollment_pairwise_text = st.sidebar.text_input(
        "Enrollment pairwise similarity",
        value="",
    )
    try:
        required = {
            "Match threshold": _parse_required_threshold(match_text),
            "Ambiguity margin": _parse_required_threshold(margin_text),
            "Minimum face quality": _parse_required_threshold(quality_text),
            "Replacement similarity": _parse_required_threshold(replacement_text),
        }
        return PrototypeThresholds(
            match_threshold=required["Match threshold"],
            ambiguity_margin=required["Ambiguity margin"],
            minimum_face_quality=required["Minimum face quality"],
            identity_replacement_similarity_threshold=required["Replacement similarity"],
            minimum_feature_norm=_parse_optional_threshold(feature_norm_text),
            enrollment_pairwise_similarity=_parse_optional_threshold(enrollment_pairwise_text),
        )
    except ValueError as exc:
        st.sidebar.warning(str(exc))
        return None


def _model_status(st: Any, settings: FaceXSettings) -> None:
    detector_ok = Path(settings.SCRFD_MODEL_PATH).exists()
    embedder_ok = Path(settings.ADAFACE_CHECKPOINT_PATH).exists()
    left, right, third = st.columns(3)
    left.metric("SCRFD", "ready" if detector_ok else "missing")
    right.metric("AdaFace", "ready" if embedder_ok else "missing")
    third.metric("Prototype DB", str(DATABASE_PATH.name))


def _render_enrollment(
    st: Any,
    settings: FaceXSettings,
    database: PrototypeFaceDatabase,
    thresholds: PrototypeThresholds | None,
) -> None:
    display_name = st.text_input("Display name")
    consent_reference = st.text_input("Consent reference", value="local-consent")
    consent_confirmed = st.checkbox("Consent confirmed")
    uploads = st.file_uploader(
        "Enrollment image",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
    )
    pairwise_required = len(uploads) > 1 and (
        thresholds is None or thresholds.enrollment_pairwise_similarity is None
    )
    disabled = (
        thresholds is None
        or not display_name.strip()
        or not consent_reference.strip()
        or not consent_confirmed
        or not uploads
        or pairwise_required
    )
    if pairwise_required:
        st.warning("Multiple enrollment images require an enrollment pairwise threshold.")
    if st.button("Enroll", disabled=disabled):
        assert thresholds is not None
        image_paths = [_save_uploaded_file(upload, UPLOAD_DIR) for upload in uploads]
        try:
            store = database.load_embedding_store()
            service = LocalEnrollmentService(
                detector=_load_detector(settings),
                tracker=ByteTrackFaceTracker(),
                aligner=FaceAligner(),
                quality_evaluator=FaceQualityEvaluator(
                    QualityConfig(
                        minimum_face_quality=thresholds.minimum_face_quality,
                        minimum_feature_norm=thresholds.minimum_feature_norm,
                        minimum_face_width=settings.MINIMUM_FACE_WIDTH,
                        minimum_face_height=settings.MINIMUM_FACE_HEIGHT,
                    )
                ),
                embedder=_load_embedder(settings),
                embedding_store=store,
                config=EnrollmentConfig(
                    minimum_images=1,
                    maximum_images=20,
                    minimum_pairwise_similarity=thresholds.enrollment_pairwise_similarity,
                ),
            )
            result = service.enroll_person(
                display_name=display_name.strip(),
                image_paths=image_paths,
                consent_reference=consent_reference.strip(),
                created_by="streamlit-prototype",
            )
        except Exception as exc:
            st.error(str(exc))
            return
        if result.status == EnrollmentStatus.COMPLETED:
            embedding_count = len(
                [record for record in store.records if record.person_id == result.person_id]
            )
            database.save_enrollment(
                result=result,
                display_name=display_name.strip(),
                consent_reference=consent_reference.strip(),
                records=store.records,
            )
            st.success(f"Enrolled {display_name.strip()} as {result.person_id}")
            st.write(
                {
                    "accepted_samples": result.accepted_samples,
                    "rejected_samples": result.rejected_samples,
                    "embeddings": embedding_count,
                }
            )
        else:
            st.error(result.error_message or "Enrollment failed")
            st.dataframe([sample.__dict__ for sample in result.samples])


def _render_people(st: Any, database: PrototypeFaceDatabase) -> None:
    people = database.list_people()
    if not people:
        st.info("No enrolled people yet.")
        return
    st.dataframe(
        [
            {
                "person_id": person.person_id,
                "display_name": person.display_name,
                "consent_reference": person.consent_reference,
                "active_embedding_count": person.active_embedding_count,
                "created_at": person.created_at,
            }
            for person in people
        ],
        use_container_width=True,
    )
    st.subheader("Remove person")
    selected_person = st.selectbox(
        "Person",
        options=people,
        format_func=lambda person: f"{person.display_name} ({person.person_id})",
    )
    confirm = st.checkbox(
        "Remove this person from prototype recognition",
        key=f"remove-confirm-{selected_person.person_id}",
    )
    if st.button("Remove selected person", disabled=not confirm):
        removed = database.remove_person(selected_person.person_id)
        if removed:
            st.success(f"Removed {selected_person.display_name} from prototype recognition.")
            st.rerun()
        else:
            st.warning("That person was already removed.")


def _render_video_recognition(
    st: Any,
    settings: FaceXSettings,
    database: PrototypeFaceDatabase,
    thresholds: PrototypeThresholds | None,
) -> None:
    upload = st.file_uploader("Video", type=["mp4", "mov", "avi", "mkv"])
    if upload is not None:
        st.subheader("Original video")
        st.video(upload.getvalue())
    col_a, col_b = st.columns(2)
    frame_stride = int(col_a.slider("Frame stride", min_value=1, max_value=30, value=5))
    max_processed_frames = int(
        col_b.slider("Max processed frames", min_value=10, max_value=1000, value=120, step=10)
    )
    store = database.load_embedding_store()
    disabled = thresholds is None or upload is None or not store.records
    if not store.records:
        st.warning("Enroll at least one person before video recognition.")
    if st.button("Process video", disabled=disabled):
        assert thresholds is not None
        assert upload is not None
        video_path = _save_uploaded_file(upload, VIDEO_DIR)
        output_path = VIDEO_DIR / f"annotated-{uuid.uuid4().hex}.mp4"
        progress = st.progress(0)
        preview = st.empty()
        seen_preview = st.empty()
        try:
            service = _build_recognition_service(settings, store, thresholds)
            summary, last_result, people_seen, detection_rows = _process_video(
                video_path=video_path,
                output_path=output_path,
                service=service,
                frame_stride=frame_stride,
                max_processed_frames=max_processed_frames,
                progress=progress,
                preview=preview,
                seen_preview=seen_preview,
            )
        except Exception as exc:
            st.error(str(exc))
            return
        st.success(f"Processed {summary['processed_frames']} frames")
        st.subheader("Annotated video")
        st.video(output_path.read_bytes())
        st.subheader("People seen in video")
        if people_seen:
            st.dataframe(people_seen, use_container_width=True)
        else:
            st.info("No enrolled people were matched in the processed frames.")
        st.write(summary)
        if detection_rows:
            st.subheader("All processed detections")
            st.dataframe(detection_rows, use_container_width=True)
        if last_result is not None:
            st.subheader("Last processed frame")
            st.dataframe(last_result.detections, use_container_width=True)


def _build_recognition_service(
    settings: FaceXSettings,
    store: Any,
    thresholds: PrototypeThresholds,
) -> LocalImageRecognitionService:
    matcher = IdentityMatcher(
        store,
        MatchThresholds(
            match_threshold=thresholds.match_threshold,
            ambiguity_margin=thresholds.ambiguity_margin,
            minimum_face_quality=thresholds.minimum_face_quality,
            top_k=settings.VECTOR_TOP_K,
        ),
    )
    temporal_manager = TemporalIdentityManager(
        TemporalConfig(
            confirmation_window_frames=settings.CONFIRMATION_WINDOW_FRAMES,
            minimum_confirmation_frames=settings.MINIMUM_CONFIRMATION_FRAMES,
            maximum_conflicting_frames=settings.MAXIMUM_CONFLICTING_FRAMES,
            identity_replacement_min_frames=settings.IDENTITY_REPLACEMENT_MIN_FRAMES,
            identity_replacement_similarity_threshold=(
                thresholds.identity_replacement_similarity_threshold
            ),
            recognition_cooldown_frames=settings.RECOGNITION_COOLDOWN_FRAMES,
        )
    )
    return LocalImageRecognitionService(
        detector=_load_detector(settings),
        tracker=ByteTrackFaceTracker(),
        aligner=FaceAligner(),
        quality_evaluator=FaceQualityEvaluator(
            QualityConfig(
                minimum_face_quality=thresholds.minimum_face_quality,
                minimum_feature_norm=thresholds.minimum_feature_norm,
                minimum_face_width=settings.MINIMUM_FACE_WIDTH,
                minimum_face_height=settings.MINIMUM_FACE_HEIGHT,
            )
        ),
        embedder=_load_embedder(settings),
        matcher=matcher,
        temporal_manager=temporal_manager,
        camera_id="streamlit-video",
    )


def _process_video(
    video_path: Path,
    output_path: Path,
    service: LocalImageRecognitionService,
    frame_stride: int,
    max_processed_frames: int,
    progress: Any,
    preview: Any | None = None,
    seen_preview: Any | None = None,
) -> tuple[
    dict[str, object],
    PipelineResult | None,
    list[dict[str, object]],
    list[dict[str, object]],
]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError("Could not open uploaded video")
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if width <= 0 or height <= 0:
        raise RuntimeError("Uploaded video has invalid dimensions")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, fps / frame_stride),
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Could not create annotated video")
    processed = 0
    frame_number = 0
    last_result: PipelineResult | None = None
    seen_people: dict[str, dict[str, object]] = {}
    detection_rows: list[dict[str, object]] = []
    try:
        while processed < max_processed_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            if frame_number % frame_stride != 0:
                continue
            result = service.recognise_frame(frame, frame_number=frame_number)
            annotated = _draw_detections(frame, result)
            writer.write(annotated)
            processed += 1
            last_result = result
            _update_seen_people(seen_people, result)
            detection_rows.extend(_detection_rows(result))
            denominator = max(1, min(max_processed_frames, total_frames // frame_stride or 1))
            progress.progress(min(1.0, processed / denominator))
            if preview is not None:
                preview.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption=f"Latest annotated frame: {frame_number}",
                    channels="RGB",
                )
            if seen_preview is not None:
                rows = _people_seen_rows(seen_people)
                if rows:
                    seen_preview.dataframe(rows, use_container_width=True)
    finally:
        capture.release()
        writer.release()
    people_seen = _people_seen_rows(seen_people)
    return (
        {
            "source": video_path.name,
            "output": output_path.name,
            "processed_frames": processed,
            "frame_stride": frame_stride,
            "source_fps": round(fps, 2),
            "output_fps": round(max(1.0, fps / frame_stride), 2),
            "people_seen": len(people_seen),
            "detections_seen": len(detection_rows),
        },
        last_result,
        people_seen,
        detection_rows,
    )


def _update_seen_people(
    seen_people: dict[str, dict[str, object]],
    result: PipelineResult,
) -> None:
    """Aggregate matched enrolled people across processed video frames."""

    for detection in result.detections:
        person_id = detection.get("person_id")
        display_name = detection.get("display_name")
        if person_id is None or not display_name:
            continue
        key = str(person_id)
        entry = seen_people.setdefault(
            key,
            {
                "display_name": str(display_name),
                "person_id": key,
                "frames_seen": 0,
                "best_similarity": None,
                "best_quality": None,
                "last_status": None,
                "last_track_id": None,
                "first_frame": result.frame_number,
                "last_frame": result.frame_number,
            },
        )
        entry["frames_seen"] = int(entry["frames_seen"]) + 1
        entry["last_status"] = detection.get("identity_status")
        entry["last_track_id"] = detection.get("track_id")
        entry["last_frame"] = result.frame_number
        similarity = _number_or_none(detection.get("similarity_score"))
        quality = _number_or_none(detection.get("quality_score"))
        if similarity is not None:
            current_similarity = _number_or_none(entry.get("best_similarity"))
            entry["best_similarity"] = (
                similarity
                if current_similarity is None
                else max(current_similarity, similarity)
            )
        if quality is not None:
            current_quality = _number_or_none(entry.get("best_quality"))
            entry["best_quality"] = (
                quality if current_quality is None else max(current_quality, quality)
            )


def _people_seen_rows(seen_people: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    """Return stable display rows for matched enrolled people."""

    rows: list[dict[str, object]] = []
    for entry in seen_people.values():
        rows.append(
            {
                "display_name": entry["display_name"],
                "person_id": entry["person_id"],
                "frames_seen": entry["frames_seen"],
                "best_similarity": _rounded_number(entry.get("best_similarity")),
                "best_quality": _rounded_number(entry.get("best_quality")),
                "last_status": entry["last_status"],
                "last_track_id": entry["last_track_id"],
                "first_frame": entry["first_frame"],
                "last_frame": entry["last_frame"],
            }
        )
    return sorted(rows, key=lambda row: (-int(row["frames_seen"]), str(row["display_name"])))


def _detection_rows(result: PipelineResult) -> list[dict[str, object]]:
    """Flatten one frame's detections for display without exposing embeddings."""

    rows: list[dict[str, object]] = []
    for detection in result.detections:
        rows.append(
            {
                "frame_number": result.frame_number,
                "track_id": detection.get("track_id"),
                "display_name": detection.get("display_name"),
                "person_id": detection.get("person_id"),
                "identity_status": detection.get("identity_status"),
                "match_decision": detection.get("match_decision"),
                "similarity_score": _rounded_number(detection.get("similarity_score")),
                "quality_score": _rounded_number(detection.get("quality_score")),
                "confidence": _rounded_number(detection.get("confidence")),
                "bounding_box": detection.get("bounding_box"),
            }
        )
    return rows


def _number_or_none(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _rounded_number(value: object) -> float | None:
    number = _number_or_none(value)
    return None if number is None else round(number, 4)


def _draw_detections(frame: np.ndarray, result: PipelineResult) -> np.ndarray:
    annotated = frame.copy()
    for detection in result.detections:
        box = detection.get("bounding_box")
        if not isinstance(box, (tuple, list)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(value) for value in box]
        display_name = detection.get("display_name")
        status = str(detection.get("identity_status") or "")
        similarity = detection.get("similarity_score")
        if display_name:
            label = f"{display_name} {float(similarity or 0.0):.3f} {status}"
            color = (40, 180, 80)
        else:
            label = status or str(detection.get("match_decision") or "UNKNOWN")
            color = (40, 160, 220)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        _draw_label(annotated, label, x1, max(0, y1 - 8), color)
    return annotated


def _draw_label(
    frame: np.ndarray,
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    top = max(0, y - text_height - baseline - 4)
    right = min(frame.shape[1] - 1, x + text_width + 8)
    cv2.rectangle(frame, (x, top), (right, y + baseline), color, -1)
    cv2.putText(frame, label, (x + 4, y - 4), font, scale, (255, 255, 255), thickness)


def _save_uploaded_file(upload: Any, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    suffix = Path(upload.name).suffix.lower() or ".bin"
    path = folder / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(upload.getbuffer())
    return path


def _optional_number_text(value: float | None) -> str:
    return "" if value is None else str(value)


def _parse_required_threshold(value: str) -> float:
    threshold = _parse_optional_threshold(value)
    if threshold is None:
        raise ValueError("Enter calibrated thresholds before running recognition.")
    return threshold


def _parse_optional_threshold(value: str) -> float | None:
    if not value.strip():
        return None
    threshold = float(value)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("Thresholds must be between 0 and 1.")
    return threshold


def _load_detector(settings: FaceXSettings) -> SCRFDFaceDetector:
    return _load_detector_cached(
        settings.SCRFD_MODEL_PATH,
        settings.SCRFD_MODEL_VERSION,
        settings.SCRFD_CHECKPOINT_HASH,
        settings.SCRFD_MODEL_SOURCE,
        settings.SCRFD_MODEL_LICENSE,
        settings.SCRFD_MODEL_LICENSE_VERSION,
        settings.SCRFD_COMMERCIAL_USE_ALLOWED,
        settings.SCRFD_TRAINING_DATASET,
        settings.SCRFD_TRAINING_DATASET_LICENSE,
        settings.SCRFD_DEVICE,
        settings.SCRFD_DETECTION_THRESHOLD,
        settings.SCRFD_NMS_THRESHOLD,
        settings.MINIMUM_FACE_WIDTH,
        settings.MINIMUM_FACE_HEIGHT,
        settings.MAXIMUM_FACES_PER_FRAME,
        settings.DETECTION_FRAME_INTERVAL,
    )


def _load_embedder(settings: FaceXSettings) -> AdaFaceEmbedder:
    return _load_embedder_cached(
        settings.ADAFACE_CHECKPOINT_PATH,
        settings.ADAFACE_CHECKPOINT_HASH,
        settings.ADAFACE_MODEL_VERSION,
        settings.ADAFACE_MODEL_SOURCE,
        settings.ADAFACE_MODEL_LICENSE,
        settings.ADAFACE_MODEL_LICENSE_VERSION,
        settings.ADAFACE_COMMERCIAL_USE_ALLOWED,
        settings.ADAFACE_TRAINING_DATASET,
        settings.ADAFACE_TRAINING_DATASET_LICENSE,
        settings.ADAFACE_BACKBONE,
        settings.ADAFACE_DEVICE,
        settings.ADAFACE_EMBEDDING_DIMENSION,
        settings.ADAFACE_ALIGNMENT_VERSION,
    )


@st.cache_resource(show_spinner=False)
def _load_detector_cached(
    model_path: str,
    model_version: str,
    checkpoint_hash: str,
    model_source: str,
    model_license: str,
    model_license_version: str,
    commercial_use_allowed: bool | None,
    training_dataset: str,
    training_dataset_license: str,
    device: str,
    detection_threshold: float,
    nms_threshold: float,
    minimum_face_width: int,
    minimum_face_height: int,
    maximum_faces_per_frame: int,
    detection_frame_interval: int,
) -> SCRFDFaceDetector:
    return SCRFDFaceDetector(
        DetectionConfig(
            model_path=model_path,
            model_version=model_version,
            checkpoint_hash=checkpoint_hash,
            model_source=model_source,
            model_license=model_license,
            model_license_version=model_license_version,
            commercial_use_allowed=commercial_use_allowed,
            training_dataset=training_dataset,
            training_dataset_license=training_dataset_license,
            device=device,
            detection_threshold=detection_threshold,
            nms_threshold=nms_threshold,
            minimum_face_width=minimum_face_width,
            minimum_face_height=minimum_face_height,
            maximum_faces_per_frame=maximum_faces_per_frame,
            detection_frame_interval=detection_frame_interval,
        )
    )


@st.cache_resource(show_spinner=False)
def _load_embedder_cached(
    checkpoint_path: str,
    checkpoint_hash: str,
    model_version: str,
    model_source: str,
    model_license: str,
    model_license_version: str,
    commercial_use_allowed: bool | None,
    training_dataset: str,
    training_dataset_license: str,
    backbone: str,
    device: str,
    embedding_dimension: int,
    alignment_version: str,
) -> AdaFaceEmbedder:
    return AdaFaceEmbedder(
        AdaFaceConfig(
            checkpoint_path=checkpoint_path,
            checkpoint_hash=checkpoint_hash,
            model_version=model_version,
            checkpoint_identifier="adaface_ir50_ms1mv2",
            backbone=backbone,
            device=device,
            embedding_dimension=embedding_dimension,
            alignment_version=alignment_version,
            model_source=model_source,
            model_license=model_license,
            model_license_version=model_license_version,
            commercial_use_allowed=commercial_use_allowed,
            training_dataset=training_dataset,
            training_dataset_license=training_dataset_license,
        )
    )


if __name__ == "__main__":
    main()
