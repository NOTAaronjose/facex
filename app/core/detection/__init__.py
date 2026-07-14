"""SCRFD detection components."""

from app.core.detection.base import FaceDetector
from app.core.detection.scrfd_detector import DetectionConfig, SCRFDFaceDetector

__all__ = ["DetectionConfig", "FaceDetector", "SCRFDFaceDetector"]
