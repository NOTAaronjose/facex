"""Detection-to-track association utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.core.detection.postprocessing import bbox_iou


@dataclass(frozen=True)
class AssociationResult:
    """Association result between tracks and detections."""

    matches: list[tuple[int, int]]
    unmatched_tracks: list[int]
    unmatched_detections: list[int]


def associate_by_iou(
    track_boxes: Sequence[tuple[float, float, float, float]],
    detection_boxes: Sequence[tuple[float, float, float, float]],
    minimum_iou: float,
) -> AssociationResult:
    """Associate tracks and detections by maximum IoU.

    Uses scipy's Hungarian solver when available and a deterministic greedy
    fallback otherwise.
    """

    if not track_boxes or not detection_boxes:
        return AssociationResult(
            matches=[],
            unmatched_tracks=list(range(len(track_boxes))),
            unmatched_detections=list(range(len(detection_boxes))),
        )
    iou_matrix = np.array(
        [
            [bbox_iou(track_box, detection_box) for detection_box in detection_boxes]
            for track_box in track_boxes
        ],
        dtype=np.float32,
    )
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

        row_indices, col_indices = linear_sum_assignment(1.0 - iou_matrix)
        pairs = [
            (int(row), int(col))
            for row, col in zip(row_indices, col_indices, strict=True)
        ]
    except Exception:
        candidates = [
            (float(iou_matrix[row, col]), row, col)
            for row in range(iou_matrix.shape[0])
            for col in range(iou_matrix.shape[1])
        ]
        candidates.sort(reverse=True)
        used_rows: set[int] = set()
        used_cols: set[int] = set()
        pairs = []
        for score, row, col in candidates:
            if score < minimum_iou:
                break
            if row in used_rows or col in used_cols:
                continue
            pairs.append((row, col))
            used_rows.add(row)
            used_cols.add(col)
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_detections: set[int] = set()
    for row, col in pairs:
        if iou_matrix[row, col] >= minimum_iou:
            matches.append((row, col))
            matched_tracks.add(row)
            matched_detections.add(col)
    return AssociationResult(
        matches=matches,
        unmatched_tracks=[
            index for index in range(len(track_boxes)) if index not in matched_tracks
        ],
        unmatched_detections=[
            index for index in range(len(detection_boxes)) if index not in matched_detections
        ],
    )
