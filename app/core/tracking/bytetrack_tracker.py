"""ByteTrack-style face tracker."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from app.core.tracking.association import associate_by_iou
from app.core.tracking.base import FaceTracker
from app.domain.detections import FaceDetection
from app.domain.tracks import TrackedFace


@dataclass(frozen=True)
class ByteTrackConfig:
    """ByteTrack configuration."""

    track_high_threshold: float = 0.6
    track_low_threshold: float = 0.1
    new_track_threshold: float = 0.7
    match_threshold: float = 0.3
    track_buffer_frames: int = 30


@dataclass
class _Track:
    track_id: int
    detection: FaceDetection
    frames_tracked: int
    last_frame_number: int
    frames_since_detection: int = 0
    is_lost: bool = False
    velocity: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def predicted_box(self) -> tuple[float, float, float, float]:
        box = self.detection.bounding_box
        values = tuple(
            float(value + delta)
            for value, delta in zip(box, self.velocity, strict=True)
        )
        return (values[0], values[1], values[2], values[3])

    def update(self, detection: FaceDetection, frame_number: int) -> None:
        old_box = self.detection.bounding_box
        new_box = detection.bounding_box
        frame_delta = max(1, frame_number - self.last_frame_number)
        deltas = tuple(
            (float(new_value) - float(old_value)) / frame_delta
            for old_value, new_value in zip(old_box, new_box, strict=True)
        )
        self.velocity = (deltas[0], deltas[1], deltas[2], deltas[3])
        self.detection = detection
        self.frames_tracked += 1
        self.last_frame_number = frame_number
        self.frames_since_detection = 0
        self.is_lost = False

    def mark_missed(self) -> None:
        self.frames_since_detection += 1
        self.is_lost = True

    def as_tracked_face(self) -> TrackedFace:
        return TrackedFace(
            track_id=self.track_id,
            detection=self.detection,
            frames_tracked=self.frames_tracked,
            frames_since_detection=self.frames_since_detection,
            is_confirmed=self.frames_tracked >= 2 and not self.is_lost,
        )


class ByteTrackFaceTracker(FaceTracker):
    """Detection-driven tracker with ByteTrack's high/low confidence association."""

    def __init__(self, config: ByteTrackConfig | None = None) -> None:
        self._config = config or ByteTrackConfig()
        self._id_counter = itertools.count(1)
        self._tracks: dict[int, _Track] = {}
        self._lost_tracks: dict[int, _Track] = {}

    def update(
        self,
        detections: list[FaceDetection],
        frame_number: int,
    ) -> list[TrackedFace]:
        """Update tracker state immediately after detection."""

        high = [
            detection
            for detection in detections
            if detection.confidence >= self._config.track_high_threshold
        ]
        low = [
            detection
            for detection in detections
            if (
                self._config.track_low_threshold
                <= detection.confidence
                < self._config.track_high_threshold
            )
        ]
        track_ids = list(self._tracks.keys())
        unmatched_track_indices = list(range(len(track_ids)))
        unmatched_high_indices = list(range(len(high)))
        if track_ids and high:
            active_boxes = [self._tracks[track_id].predicted_box() for track_id in track_ids]
            high_boxes = [_float_box(detection.bounding_box) for detection in high]
            association = associate_by_iou(
                active_boxes,
                high_boxes,
                minimum_iou=self._config.match_threshold,
            )
            for track_index, detection_index in association.matches:
                self._tracks[track_ids[track_index]].update(high[detection_index], frame_number)
            unmatched_track_indices = association.unmatched_tracks
            unmatched_high_indices = association.unmatched_detections

        unmatched_track_ids = [track_ids[index] for index in unmatched_track_indices]
        unmatched_low_indices = list(range(len(low)))
        if unmatched_track_ids and low:
            boxes = [self._tracks[track_id].predicted_box() for track_id in unmatched_track_ids]
            low_boxes = [_float_box(detection.bounding_box) for detection in low]
            association = associate_by_iou(
                boxes,
                low_boxes,
                minimum_iou=self._config.match_threshold,
            )
            for track_index, detection_index in association.matches:
                self._tracks[unmatched_track_ids[track_index]].update(
                    low[detection_index],
                    frame_number,
                )
            unmatched_track_ids = [
                unmatched_track_ids[index] for index in association.unmatched_tracks
            ]
            unmatched_low_indices = association.unmatched_detections

        for track_id in unmatched_track_ids:
            self._tracks[track_id].mark_missed()

        for detection_index in unmatched_high_indices:
            detection = high[detection_index]
            if detection.confidence >= self._config.new_track_threshold:
                self._create_track(detection, frame_number)

        for detection_index in unmatched_low_indices:
            _ = low[detection_index]

        self._expire_tracks()
        return self.get_active_tracks()

    def get_active_tracks(self) -> list[TrackedFace]:
        """Return active tracks."""

        return [
            track.as_tracked_face()
            for track in self._tracks.values()
            if not track.is_lost
        ]

    def get_lost_tracks(self) -> list[TrackedFace]:
        """Return recently lost tracks."""

        return [track.as_tracked_face() for track in self._lost_tracks.values()]

    def _create_track(self, detection: FaceDetection, frame_number: int) -> None:
        track_id = next(self._id_counter)
        self._tracks[track_id] = _Track(
            track_id=track_id,
            detection=detection,
            frames_tracked=1,
            last_frame_number=frame_number,
        )

    def _expire_tracks(self) -> None:
        for track_id in list(self._tracks.keys()):
            track = self._tracks[track_id]
            if track.is_lost:
                self._lost_tracks[track_id] = track
            if track.frames_since_detection > self._config.track_buffer_frames:
                self._lost_tracks.pop(track_id, None)
                del self._tracks[track_id]


def _float_box(box: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
    return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
