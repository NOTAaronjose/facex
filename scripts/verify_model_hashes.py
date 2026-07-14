"""Verify configured model checkpoint hashes."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import FaceXSettings  # noqa: E402
from app.core.embedding.model_loader import sha256_file  # noqa: E402


def main() -> int:
    """Print model hashes and compare configured values when present."""

    settings = FaceXSettings()
    pairs = [
        ("SCRFD", settings.SCRFD_MODEL_PATH, settings.SCRFD_CHECKPOINT_HASH),
        ("AdaFace", settings.ADAFACE_CHECKPOINT_PATH, settings.ADAFACE_CHECKPOINT_HASH),
    ]
    exit_code = 0
    for label, path_string, expected in pairs:
        path = Path(path_string)
        if not path.exists():
            print(f"{label}: missing {path}")
            exit_code = 1
            continue
        actual = sha256_file(path)
        print(f"{label}: {actual}  {path}")
        if expected and actual.lower() != expected.lower():
            print(f"{label}: hash mismatch, expected {expected}")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
