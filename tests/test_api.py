"""
Integration tests for the FastAPI endpoints.

Uses httpx.AsyncClient against the real app (with the actual
face_recognition model), so these tests require the face_recognition
library to be installed.
"""

import io
import json
import os
import sys

import pytest
import httpx

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app


@pytest.fixture
def client():
    """Synchronous test client."""
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c


def _make_test_image(width: int = 200, height: int = 200) -> bytes:
    """Create a minimal PNG image for testing."""
    from PIL import Image
    img = Image.new("RGB", (width, height), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "model" in data
        assert "device" in data
        assert "available_models" in data

    def test_response_has_request_id(self, client):
        resp = client.get("/api/v1/health")
        assert "x-request-id" in resp.headers
        assert "x-process-time" in resp.headers


class TestDetectEndpoint:
    def test_detect_with_blank_image(self, client):
        """A blank image should return 0 faces."""
        image_bytes = _make_test_image()
        resp = client.post(
            "/api/v1/detect",
            files={"file": ("test.png", image_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["faces_count"] == 0
        assert data["faces"] == []

    def test_detect_empty_upload(self, client):
        resp = client.post(
            "/api/v1/detect",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert resp.status_code == 400


class TestEncodeEndpoint:
    def test_encode_with_blank_image(self, client):
        image_bytes = _make_test_image()
        resp = client.post(
            "/api/v1/encode",
            files={"file": ("test.png", image_bytes, "image/png")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["faces_count"] == 0


class TestCompareEndpoint:
    def test_compare_no_faces(self, client):
        img1 = _make_test_image()
        img2 = _make_test_image(100, 100)
        resp = client.post(
            "/api/v1/compare",
            files=[
                ("file1", ("img1.png", img1, "image/png")),
                ("file2", ("img2.png", img2, "image/png")),
            ],
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["matched"] is False


class TestIdentifyEndpoint:
    def test_identify_no_probe_face(self, client):
        img = _make_test_image()
        resp = client.post(
            "/api/v1/identify",
            files=[("file", ("test.png", img, "image/png"))],
            data={
                "gallery_encodings": json.dumps([]),
                "tolerance": "0.6",
                "top_k": "5",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        # No face in blank image → error message
        assert "error" in data or data.get("matches") == []
