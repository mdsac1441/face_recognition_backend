"""
Unit tests for the model registry.
"""

import pytest

from models.base import BaseFaceModel, ModelCapability, BoundingBox, FaceEncoding, ComparisonResult
from models.registry import ModelRegistry, register_model

import numpy as np
from typing import List, Optional


class TestModelRegistry:
    """Test suite for ModelRegistry."""

    def setup_method(self):
        # Keep track of original models to restore later
        self._original = dict(ModelRegistry._models)

    def teardown_method(self):
        ModelRegistry._models = self._original

    def test_register_and_get(self):
        @register_model("test_model")
        class TestModel(BaseFaceModel):
            @property
            def name(self) -> str:
                return "test_model"

            @property
            def capabilities(self) -> ModelCapability:
                return ModelCapability.DETECT

            def initialize(self, device: str = "cpu") -> None:
                self.device = device

            def detect_faces(self, image: np.ndarray) -> List[BoundingBox]:
                return []

            def encode_faces(self, image: np.ndarray, known_locations=None) -> List[FaceEncoding]:
                return []

            def compare_faces(self, target, candidates, tolerance=0.6) -> List[ComparisonResult]:
                return []

        assert "test_model" in ModelRegistry.available()
        model_cls = ModelRegistry.get("test_model")
        assert model_cls is TestModel

    def test_get_missing_model(self):
        with pytest.raises(KeyError, match="not found"):
            ModelRegistry.get("nonexistent_model_xyz_123")

    def test_create_initializes_model(self):
        @register_model("init_test_model")
        class InitTestModel(BaseFaceModel):
            @property
            def name(self) -> str:
                return "init_test_model"

            @property
            def capabilities(self) -> ModelCapability:
                return ModelCapability.DETECT

            def initialize(self, device: str = "cpu") -> None:
                self.device = device

            def detect_faces(self, image: np.ndarray) -> List[BoundingBox]:
                return []

            def encode_faces(self, image: np.ndarray, known_locations=None) -> List[FaceEncoding]:
                return []

            def compare_faces(self, target, candidates, tolerance=0.6) -> List[ComparisonResult]:
                return []

        instance = ModelRegistry.create("init_test_model", device="gpu")
        assert instance.device == "gpu"

    def test_available_lists_models(self):
        models = ModelRegistry.available()
        assert isinstance(models, list)


class TestBoundingBox:
    def test_dimensions(self):
        box = BoundingBox(top=10, right=110, bottom=90, left=10)
        assert box.width == 100
        assert box.height == 80


class TestFaceRecognitionModel:
    """Verify the face_recognition model was registered."""

    def test_registered(self):
        # Importing the module triggers @register_model
        import models.face_rec_model  # noqa: F401
        assert "face_recognition" in ModelRegistry.available()

    def test_capabilities(self):
        import models.face_rec_model  # noqa: F401
        model = ModelRegistry.create("face_recognition", device="cpu")
        caps = model.capabilities
        assert ModelCapability.DETECT in caps
        assert ModelCapability.ENCODE in caps
        assert ModelCapability.COMPARE in caps
