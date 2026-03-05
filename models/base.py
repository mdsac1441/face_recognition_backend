"""
Abstract base class that every face-recognition backend must implement.
"""

from abc import ABC, abstractmethod
from enum import Flag, auto
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ── Data types ──────────────────────────────────────────────────────

@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Face location in pixel coordinates (top, right, bottom, left)."""
    top: int
    right: int
    bottom: int
    left: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True, slots=True)
class FaceEncoding:
    """128-d (or N-d) face embedding + optional source location."""
    vector: np.ndarray
    bounding_box: Optional[BoundingBox] = None


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Result of comparing two face encodings."""
    matched: bool
    distance: float
    index: int = 0  # index in the candidate list


# ── Capabilities ────────────────────────────────────────────────────

class ModelCapability(Flag):
    DETECT = auto()
    ENCODE = auto()
    COMPARE = auto()


# ── Abstract model ──────────────────────────────────────────────────

class BaseFaceModel(ABC):
    """
    Contract that every pluggable model backend must satisfy.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique model identifier."""
        ...

    @property
    @abstractmethod
    def capabilities(self) -> ModelCapability:
        """Bit-flags of what this model can do."""
        ...

    @abstractmethod
    def initialize(self, device: str = "cpu") -> None:
        """One-time setup (load weights, warm up, etc.)."""
        ...

    @abstractmethod
    def detect_faces(self, image: np.ndarray) -> List[BoundingBox]:
        """Return bounding boxes for every face found."""
        ...

    @abstractmethod
    def encode_faces(
        self,
        image: np.ndarray,
        known_locations: Optional[List[BoundingBox]] = None,
    ) -> List[FaceEncoding]:
        """Return face encodings, optionally using pre-detected locations."""
        ...

    @abstractmethod
    def compare_faces(
        self,
        target_encoding: np.ndarray,
        candidate_encodings: List[np.ndarray],
        tolerance: float = 0.6,
    ) -> List[ComparisonResult]:
        """Compare *target* against *candidates* and return matches."""
        ...

    def shutdown(self) -> None:
        """Optional cleanup hook."""
        pass
