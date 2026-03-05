"""
Application configuration via environment variables.
Uses pydantic-settings for validation and type coercion.
"""

from enum import Enum
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field


class DeviceType(str, Enum):
    CPU = "cpu"
    GPU = "gpu"


class DetectionModelType(str, Enum):
    AUTO = "auto"  # hog on CPU, cnn on GPU
    HOG = "hog"    # Histogram of Oriented Gradients (fast, CPU-friendly)
    CNN = "cnn"    # Convolutional Neural Network (accurate, GPU-accelerated)


class Settings(BaseSettings):
    # ── Device & Model ──────────────────────────────────────────────
    DEVICE: DeviceType = Field(default=DeviceType.CPU, description="cpu or gpu")
    MODEL_NAME: str = Field(
        default="face_recognition",
        description="Active model backend registered in the ModelRegistry",
    )
    DETECTION_MODEL: DetectionModelType = Field(
        default=DetectionModelType.AUTO,
        description="Detection model: auto (device-based), hog, or cnn",
    )

    # ── Concurrency ─────────────────────────────────────────────────
    MAX_WORKERS: int = Field(default=4, ge=1, le=32, description="Process-pool size")

    # ── Cache ───────────────────────────────────────────────────────
    CACHE_TTL: int = Field(default=3600, ge=0, description="LRU TTL in seconds")
    CACHE_MAX_SIZE: int = Field(default=1024, ge=1, description="Max LRU items")
    REDIS_URL: str = Field(default="", description="Optional Redis URL for distributed cache")

    # ── Upload limits ───────────────────────────────────────────────
    MAX_IMAGE_SIZE: int = Field(
        default=10 * 1024 * 1024,  # 10 MB
        description="Maximum upload size in bytes",
    )

    # ── Server ──────────────────────────────────────────────────────
    HOST: str = Field(default="0.0.0.0", description="Bind host")
    PORT: int = Field(default=8000, description="Bind port")
    LOG_LEVEL: str = Field(default="info", description="Logging level")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    """Cached singleton so env is parsed only once."""
    return Settings()
