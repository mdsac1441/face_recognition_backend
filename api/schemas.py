"""
Pydantic request / response schemas for the face-recognition API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Shared ──────────────────────────────────────────────────────────

class BoundingBoxSchema(BaseModel):
    top: int
    right: int
    bottom: int
    left: int
    width: Optional[int] = None
    height: Optional[int] = None


class ErrorResponse(BaseModel):
    detail: str


# ── Detection ───────────────────────────────────────────────────────

class DetectResponse(BaseModel):
    faces_count: int
    faces: List[BoundingBoxSchema]
    cached: bool = False


# ── Encoding ────────────────────────────────────────────────────────

class FaceEncodingSchema(BaseModel):
    encoding: str  # base64
    encoding_length: int
    bounding_box: Optional[BoundingBoxSchema] = None


class EncodeResponse(BaseModel):
    faces_count: int
    encodings: List[FaceEncodingSchema]
    cached: bool = False


# ── Comparison ──────────────────────────────────────────────────────

class CompareResponse(BaseModel):
    matched: bool
    distance: Optional[float] = None
    tolerance: float = 0.6
    faces_found_image1: int = 0
    faces_found_image2: int = 0
    error: Optional[str] = None
    cached: bool = False


# ── Identification ──────────────────────────────────────────────────

class IdentifyRequest(BaseModel):
    gallery_encodings: List[str] = Field(
        ..., description="List of base64-encoded face encodings"
    )
    tolerance: float = Field(default=0.6, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=100)


class MatchSchema(BaseModel):
    index: int
    distance: float
    matched: bool


class IdentifyResponse(BaseModel):
    matches: List[MatchSchema]
    probe_faces_found: int = 0
    gallery_size: int = 0
    error: Optional[str] = None


# ── Health ──────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    model: str
    device: str
    available_models: List[str]
    cache_stats: Dict[str, Any] = {}
