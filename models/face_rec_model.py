"""
Concrete face-recognition backends wrapping the `face_recognition` library.

Three registered models:
  • "face_recognition"     — auto-selects HOG/CNN based on DEVICE + DETECTION_MODEL env
  • "face_recognition_hog" — always uses HOG (fast, CPU-friendly)
  • "face_recognition_cnn" — always uses CNN (accurate, GPU-accelerated)

This lets you either:
  1. Use MODEL_NAME=face_recognition and control via DEVICE/DETECTION_MODEL env vars
  2. Explicitly pick MODEL_NAME=face_recognition_hog or face_recognition_cnn
"""

from __future__ import annotations

import logging
from typing import List, Optional

import face_recognition as fr
import numpy as np

from models.base import (
    BaseFaceModel,
    BoundingBox,
    ComparisonResult,
    FaceEncoding,
    ModelCapability,
)
from models.registry import register_model

logger = logging.getLogger(__name__)


# ── Shared implementation ───────────────────────────────────────────

class _FaceRecognitionBase(BaseFaceModel):
    """
    Shared logic for all face_recognition backends.
    Subclasses only differ in how _detection_model is resolved.
    """

    def __init__(self) -> None:
        self._detection_model: str = "hog"
        self._device: str = "cpu"

    @property
    def capabilities(self) -> ModelCapability:
        return ModelCapability.DETECT | ModelCapability.ENCODE | ModelCapability.COMPARE

    # ── Detection ───────────────────────────────────────────────────

    def detect_faces(self, image: np.ndarray) -> List[BoundingBox]:
        """
        Returns face bounding boxes.
        face_recognition returns (top, right, bottom, left) tuples.
        """
        raw_locations = fr.face_locations(image, model=self._detection_model)
        return [
            BoundingBox(top=t, right=r, bottom=b, left=l)
            for t, r, b, l in raw_locations
        ]

    # ── Encoding ────────────────────────────────────────────────────

    def encode_faces(
        self,
        image: np.ndarray,
        known_locations: Optional[List[BoundingBox]] = None,
    ) -> List[FaceEncoding]:
        """
        Compute 128-d face embeddings.  If *known_locations* is supplied the
        detection step is skipped (faster when you already have boxes).
        """
        # Fast path: caller supplied locations → no detection needed.
        if known_locations is not None:
            if not known_locations:
                return []
            locs = [(b.top, b.right, b.bottom, b.left) for b in known_locations]
            raw_encodings = fr.face_encodings(image, known_face_locations=locs)
            return [
                FaceEncoding(vector=enc, bounding_box=box)
                for enc, box in zip(raw_encodings, known_locations)
            ]

        # Default path: detect once, then encode using those locations.
        raw_locations = fr.face_locations(image, model=self._detection_model)
        if not raw_locations:
            return []

        boxes = [
            BoundingBox(top=t, right=r, bottom=b, left=l)
            for t, r, b, l in raw_locations
        ]
        raw_encodings = fr.face_encodings(image, known_face_locations=raw_locations)
        return [
            FaceEncoding(vector=enc, bounding_box=box)
            for enc, box in zip(raw_encodings, boxes)
        ]

    # ── Comparison ──────────────────────────────────────────────────

    def compare_faces(
        self,
        target_encoding: np.ndarray,
        candidate_encodings: List[np.ndarray],
        tolerance: float = 0.6,
    ) -> List[ComparisonResult]:
        """
        Compare *target* against every candidate.
        Uses face_recognition.face_distance for the raw L2 distance and
        face_recognition.compare_faces for the boolean match.
        """
        if not candidate_encodings:
            return []

        distances = fr.face_distance(candidate_encodings, target_encoding)
        matches = fr.compare_faces(candidate_encodings, target_encoding, tolerance=tolerance)

        return [
            ComparisonResult(matched=bool(m), distance=float(d), index=i)
            for i, (m, d) in enumerate(zip(matches, distances))
        ]

    def shutdown(self) -> None:
        logger.info("%s shut down.", self.name)


# ── Auto-selecting model (uses DEVICE + DETECTION_MODEL env) ────────

@register_model("face_recognition")
class FaceRecognitionModel(_FaceRecognitionBase):
    """
    Default backend — auto-selects detector based on config:
      DETECTION_MODEL=auto → hog on CPU, cnn on GPU
      DETECTION_MODEL=hog  → always HOG
      DETECTION_MODEL=cnn  → always CNN
    """

    @property
    def name(self) -> str:
        return "face_recognition"

    def initialize(self, device: str = "cpu") -> None:
        from config import get_settings
        settings = get_settings()
        self._device = device.lower()

        detection_model = settings.DETECTION_MODEL.value
        if detection_model == "auto":
            self._detection_model = "cnn" if self._device == "gpu" else "hog"
        else:
            self._detection_model = detection_model

        logger.info(
            "FaceRecognitionModel initialized — device=%s, detector=%s (config=%s)",
            self._device,
            self._detection_model,
            detection_model,
        )


# ── Explicit HOG model ──────────────────────────────────────────────

@register_model("face_recognition_hog")
class FaceRecognitionHOGModel(_FaceRecognitionBase):
    """Always uses the HOG detector — fast, CPU-friendly."""

    @property
    def name(self) -> str:
        return "face_recognition_hog"

    def initialize(self, device: str = "cpu") -> None:
        self._device = device.lower()
        self._detection_model = "hog"
        logger.info(
            "FaceRecognitionHOGModel initialized — device=%s, detector=hog",
            self._device,
        )


# ── Explicit CNN model ──────────────────────────────────────────────

@register_model("face_recognition_cnn")
class FaceRecognitionCNNModel(_FaceRecognitionBase):
    """Always uses the CNN detector — accurate, GPU-accelerated."""

    @property
    def name(self) -> str:
        return "face_recognition_cnn"

    def initialize(self, device: str = "cpu") -> None:
        self._device = device.lower()
        self._detection_model = "cnn"
        logger.info(
            "FaceRecognitionCNNModel initialized — device=%s, detector=cnn",
            self._device,
        )
