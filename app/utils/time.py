"""Time helpers for FaceX.

All persisted datetimes are timezone-aware UTC datetimes. Frame timestamps may
also be represented as POSIX seconds for compact per-frame metadata.
"""

from __future__ import annotations

from datetime import UTC, datetime


def utc_now() -> datetime:
    """Return the current timezone-aware UTC datetime."""

    return datetime.now(UTC)


def utc_timestamp() -> float:
    """Return the current POSIX timestamp in UTC."""

    return utc_now().timestamp()


def ensure_utc(value: datetime | None) -> datetime | None:
    """Return a timezone-aware UTC datetime or None."""

    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError("datetime values must be timezone-aware")
    return value.astimezone(UTC)
