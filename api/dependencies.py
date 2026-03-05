"""
FastAPI dependency-injection providers.
"""

from __future__ import annotations

from functools import lru_cache

from config import get_settings, Settings
from models.registry import ModelRegistry
from models.base import BaseFaceModel
from cache.manager import CacheManager
from services.face_service import FaceService


# ── Singleton model instance ────────────────────────────────────────

_model_instance: BaseFaceModel | None = None


def get_model() -> BaseFaceModel:
    """Return the initialised model singleton."""
    global _model_instance
    if _model_instance is None:
        settings = get_settings()
        _model_instance = ModelRegistry.create(
            name=settings.MODEL_NAME,
            device=settings.DEVICE.value,
        )
    return _model_instance


def reset_model() -> None:
    global _model_instance
    if _model_instance:
        _model_instance.shutdown()
    _model_instance = None


# ── Singleton service ───────────────────────────────────────────────

_face_service: FaceService | None = None


def get_face_service() -> FaceService:
    global _face_service
    if _face_service is None:
        _face_service = FaceService(model=get_model())
    return _face_service


def reset_face_service() -> None:
    global _face_service
    _face_service = None
