"""
API routes for the face-recognition service.

All CPU-heavy work is dispatched to the process pool via FaceService,
ensuring the event loop stays responsive for concurrent requests.
"""

from __future__ import annotations

import logging
import time
from typing import List

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)

from api.dependencies import get_face_service
from api.schemas import (
    CompareResponse,
    DetectResponse,
    EncodeResponse,
    HealthResponse,
    IdentifyRequest,
    IdentifyResponse,
)
from config import get_settings
from models.registry import ModelRegistry
from services.face_service import FaceService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["face-recognition"])


# ── Helpers ─────────────────────────────────────────────────────────

async def _read_upload(file: UploadFile) -> bytes:
    """Read and validate an uploaded image."""
    data = await file.read()
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Empty file uploaded",
        )
    settings = get_settings()
    if len(data) > settings.MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large ({len(data)} bytes). Max: {settings.MAX_IMAGE_SIZE}",
        )
    return data


# ── Health ──────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health(svc: FaceService = Depends(get_face_service)):
    settings = get_settings()
    return HealthResponse(
        status="ok",
        model=settings.MODEL_NAME,
        device=settings.DEVICE.value,
        available_models=ModelRegistry.available(),
        cache_stats=svc.cache_stats(),
    )


# ── Detection ───────────────────────────────────────────────────────

@router.post(
    "/detect",
    response_model=DetectResponse,
    summary="Detect faces in an image",
)
async def detect_faces(
    file: UploadFile = File(..., description="Image file (JPEG/PNG)"),
    svc: FaceService = Depends(get_face_service),
):
    start = time.perf_counter()
    try:
        data = await _read_upload(file)
        faces = await svc.detect(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    elapsed = time.perf_counter() - start
    logger.info("detect: %d face(s) in %.3fs", len(faces), elapsed)
    return DetectResponse(faces_count=len(faces), faces=faces)


# ── Encoding ────────────────────────────────────────────────────────

@router.post(
    "/encode",
    response_model=EncodeResponse,
    summary="Compute face encodings for an image",
)
async def encode_faces(
    file: UploadFile = File(..., description="Image file (JPEG/PNG)"),
    svc: FaceService = Depends(get_face_service),
):
    start = time.perf_counter()
    try:
        data = await _read_upload(file)
        encodings = await svc.encode(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    elapsed = time.perf_counter() - start
    logger.info("encode: %d encoding(s) in %.3fs", len(encodings), elapsed)
    return EncodeResponse(faces_count=len(encodings), encodings=encodings)


# ── Comparison ──────────────────────────────────────────────────────

@router.post(
    "/compare",
    response_model=CompareResponse,
    summary="Compare two face images",
)
async def compare_faces(
    file1: UploadFile = File(..., description="First face image"),
    file2: UploadFile = File(..., description="Second face image"),
    tolerance: float = Form(default=0.6, ge=0.0, le=1.0),
    svc: FaceService = Depends(get_face_service),
):
    start = time.perf_counter()
    try:
        data1 = await _read_upload(file1)
        data2 = await _read_upload(file2)
        result = await svc.compare(data1, data2, tolerance=tolerance)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    elapsed = time.perf_counter() - start
    logger.info("compare: matched=%s in %.3fs", result.get("matched"), elapsed)
    return CompareResponse(**result)


# ── Identification ──────────────────────────────────────────────────

@router.post(
    "/identify",
    response_model=IdentifyResponse,
    summary="Identify a face against a gallery of encodings",
)
async def identify_face(
    file: UploadFile = File(..., description="Probe face image"),
    gallery_encodings: str = Form(
        ...,
        description="JSON array of base64-encoded face encodings",
    ),
    tolerance: float = Form(default=0.6, ge=0.0, le=1.0),
    top_k: int = Form(default=5, ge=1, le=100),
    svc: FaceService = Depends(get_face_service),
):
    import json

    start = time.perf_counter()
    try:
        data = await _read_upload(file)
        gallery = json.loads(gallery_encodings)
        if not isinstance(gallery, list):
            raise ValueError("gallery_encodings must be a JSON array")
        result = await svc.identify(
            data, gallery, tolerance=tolerance, top_k=top_k
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    elapsed = time.perf_counter() - start
    logger.info("identify: %d match(es) in %.3fs", len(result.get("matches", [])), elapsed)
    return IdentifyResponse(**result)
