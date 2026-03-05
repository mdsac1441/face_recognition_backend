"""
Image utility functions: loading, validation, resizing, hashing.
"""

from __future__ import annotations

import hashlib
import io
import logging
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from config import get_settings

logger = logging.getLogger(__name__)


def validate_image_bytes(data: bytes) -> None:
    """Raise ValueError if the image is too large or unreadable."""
    settings = get_settings()
    if len(data) > settings.MAX_IMAGE_SIZE:
        raise ValueError(
            f"Image too large: {len(data)} bytes "
            f"(max {settings.MAX_IMAGE_SIZE} bytes)"
        )


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Convert raw bytes → RGB numpy array suitable for face_recognition."""
    validate_image_bytes(data)
    try:
        img = Image.open(io.BytesIO(data))
        img = img.convert("RGB")
        return np.array(img)
    except Exception as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc


def resize_image(
    image: np.ndarray,
    max_dimension: int = 1920,
) -> np.ndarray:
    """Down-scale large images to keep detection fast."""
    h, w = image.shape[:2]
    if max(h, w) <= max_dimension:
        return image
    scale = max_dimension / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    pil_img = Image.fromarray(image)
    pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
    logger.debug("Image resized from %dx%d to %dx%d", w, h, new_w, new_h)
    return np.array(pil_img)


def image_hash(data: bytes) -> str:
    """SHA-256 hex digest — used as cache key."""
    return hashlib.sha256(data).hexdigest()
