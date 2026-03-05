"""
FaceService — central business logic orchestrator.

• Resolves the active model from the registry
• Dispatches CPU-bound work to the process pool
• Caches face encodings by image hash
"""

from __future__ import annotations

import base64
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from cache.manager import CacheManager
from core.executor import run_in_executor
from core.image_utils import image_hash, load_image_from_bytes, resize_image
from models.base import BaseFaceModel, BoundingBox, ComparisonResult, FaceEncoding
from models.registry import ModelRegistry

logger = logging.getLogger(__name__)


class FaceService:
    """High-level face-recognition operations with caching & async execution."""

    def __init__(self, model: BaseFaceModel) -> None:
        self._model = model
        self._cache = CacheManager.get_cache()

    # ── Detection ───────────────────────────────────────────────────

    async def detect(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        """Detect faces and return bounding boxes."""
        cache_key = f"detect:{image_hash(image_bytes)}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache HIT for detect")
            return cached

        image = load_image_from_bytes(image_bytes)
        image = resize_image(image)
        boxes: List[BoundingBox] = await run_in_executor(
            self._model.detect_faces, image
        )

        result = [
            {
                "top": b.top,
                "right": b.right,
                "bottom": b.bottom,
                "left": b.left,
                "width": b.width,
                "height": b.height,
            }
            for b in boxes
        ]
        self._cache.set(cache_key, result)
        return result

    # ── Encoding ────────────────────────────────────────────────────

    async def encode(self, image_bytes: bytes) -> List[Dict[str, Any]]:
        """Return face encodings as base64 strings."""
        cache_key = f"encode:{image_hash(image_bytes)}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache HIT for encode")
            return cached

        image = load_image_from_bytes(image_bytes)
        image = resize_image(image)
        encodings: List[FaceEncoding] = await run_in_executor(
            self._model.encode_faces, image
        )

        result = [
            {
                "encoding": base64.b64encode(enc.vector.tobytes()).decode("ascii"),
                "encoding_length": len(enc.vector),
                "bounding_box": (
                    {
                        "top": enc.bounding_box.top,
                        "right": enc.bounding_box.right,
                        "bottom": enc.bounding_box.bottom,
                        "left": enc.bounding_box.left,
                    }
                    if enc.bounding_box
                    else None
                ),
            }
            for enc in encodings
        ]
        self._cache.set(cache_key, result)
        return result

    # ── Comparison ──────────────────────────────────────────────────

    async def compare(
        self,
        image_bytes_1: bytes,
        image_bytes_2: bytes,
        tolerance: float = 0.6,
    ) -> Dict[str, Any]:
        """Compare two face images and return distance + match flag."""
        hash1 = image_hash(image_bytes_1)
        hash2 = image_hash(image_bytes_2)
        cache_key = f"compare:{hash1}:{hash2}:{tolerance}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("Cache HIT for compare")
            return cached

        # Encode both images (reuses encode-level caching internally)
        img1 = load_image_from_bytes(image_bytes_1)
        img2 = load_image_from_bytes(image_bytes_2)
        img1 = resize_image(img1)
        img2 = resize_image(img2)

        enc1: List[FaceEncoding] = await run_in_executor(
            self._model.encode_faces, img1
        )
        enc2: List[FaceEncoding] = await run_in_executor(
            self._model.encode_faces, img2
        )

        if not enc1 or not enc2:
            result = {
                "matched": False,
                "distance": None,
                "faces_found_image1": len(enc1),
                "faces_found_image2": len(enc2),
                "error": "No face detected in one or both images",
            }
            return result

        # Compare first face of image1 against first face of image2
        comparisons: List[ComparisonResult] = await run_in_executor(
            self._model.compare_faces,
            enc1[0].vector,
            [enc2[0].vector],
            tolerance,
        )
        comp = comparisons[0]
        result = {
            "matched": comp.matched,
            "distance": round(comp.distance, 6),
            "tolerance": tolerance,
            "faces_found_image1": len(enc1),
            "faces_found_image2": len(enc2),
        }
        self._cache.set(cache_key, result)
        return result

    # ── Identification (1-to-N) ─────────────────────────────────────

    async def identify(
        self,
        probe_image_bytes: bytes,
        gallery_encodings_b64: List[str],
        tolerance: float = 0.6,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Compare *probe* face against a gallery of pre-computed encodings.
        Returns the top-k matches sorted by distance.
        """
        image = load_image_from_bytes(probe_image_bytes)
        image = resize_image(image)
        probe_encs: List[FaceEncoding] = await run_in_executor(
            self._model.encode_faces, image
        )

        if not probe_encs:
            return {"matches": [], "error": "No face detected in probe image"}

        # Decode gallery
        gallery = [
            np.frombuffer(base64.b64decode(b64), dtype=np.float64)
            for b64 in gallery_encodings_b64
        ]

        comparisons: List[ComparisonResult] = await run_in_executor(
            self._model.compare_faces,
            probe_encs[0].vector,
            gallery,
            tolerance,
        )

        # Sort by distance, take top-k
        sorted_matches = sorted(comparisons, key=lambda c: c.distance)[:top_k]
        return {
            "matches": [
                {
                    "index": m.index,
                    "distance": round(m.distance, 6),
                    "matched": m.matched,
                }
                for m in sorted_matches
            ],
            "probe_faces_found": len(probe_encs),
            "gallery_size": len(gallery),
        }

    # ── Cache stats ─────────────────────────────────────────────────

    def cache_stats(self) -> dict:
        from cache.memory_cache import MemoryCache
        if isinstance(self._cache, MemoryCache):
            return self._cache.stats
        return {"size": self._cache.size()}
