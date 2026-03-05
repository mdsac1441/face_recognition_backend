"""
Model Registry — singleton that maps model names to their classes.

Usage:
    @register_model("my_model")
    class MyModel(BaseFaceModel):
        ...

    # At runtime:
    model = ModelRegistry.create("my_model", device="gpu")
"""

from __future__ import annotations

import logging
from typing import Dict, Type

from models.base import BaseFaceModel

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Central catalogue of available face-model backends."""

    _models: Dict[str, Type[BaseFaceModel]] = {}

    @classmethod
    def register(cls, name: str, model_class: Type[BaseFaceModel]) -> None:
        if name in cls._models:
            logger.warning("Model '%s' is being re-registered — overwriting.", name)
        cls._models[name] = model_class
        logger.info("Registered model: %s", name)

    @classmethod
    def get(cls, name: str) -> Type[BaseFaceModel]:
        if name not in cls._models:
            available = ", ".join(cls._models.keys()) or "(none)"
            raise KeyError(
                f"Model '{name}' not found. Available: {available}"
            )
        return cls._models[name]

    @classmethod
    def create(cls, name: str, device: str = "cpu") -> BaseFaceModel:
        """Instantiate, initialize, and return a ready-to-use model."""
        model_class = cls.get(name)
        instance = model_class()
        instance.initialize(device=device)
        logger.info("Created model '%s' on device '%s'", name, device)
        return instance

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._models.keys())


def register_model(name: str):
    """Decorator to auto-register a model class."""
    def decorator(cls: Type[BaseFaceModel]) -> Type[BaseFaceModel]:
        ModelRegistry.register(name, cls)
        return cls
    return decorator
