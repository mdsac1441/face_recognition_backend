"""
Face Recognition Service — FastAPI application entry point.

• Registers routers & middleware
• Manages lifespan (startup / shutdown) for the process pool, cache, and model
• Configures structured logging
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from config import get_settings
from cache.manager import CacheManager
from core.executor import create_executor, shutdown_executor
from api.routes import router as face_router

# Ensure the default model is registered on import
import models.face_rec_model  # noqa: F401


# ── Logging ─────────────────────────────────────────────────────────

def _configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.LOG_LEVEL.upper(),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ── Lifespan ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hook."""
    _configure_logging()
    logger = logging.getLogger(__name__)
    settings = get_settings()

    logger.info("Starting Face Recognition Service …")
    logger.info("Device: %s | Model: %s | Workers: %d",
                settings.DEVICE.value, settings.MODEL_NAME, settings.MAX_WORKERS)

    # 1. Cache
    CacheManager.initialize(settings)

    # 2. Process pool
    create_executor()

    # 3. Eagerly initialise the model so the first request isn't slow
    from api.dependencies import get_face_service
    get_face_service()

    logger.info("Service ready ✓")
    yield

    # ── Shutdown ────────────────────────────────────────────────────
    logger.info("Shutting down …")
    from api.dependencies import reset_model, reset_face_service
    reset_face_service()
    reset_model()
    shutdown_executor()
    CacheManager.reset()
    logger.info("Shutdown complete.")


# ── App factory ─────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="Face Recognition Service",
        description=(
            "High-performance, modular face recognition API. "
            "Supports CPU / GPU switching, pluggable model backends, "
            "and in-memory / Redis caching."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    # ── CORS ────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request-ID + timing middleware ──────────────────────────────
    @app.middleware("http")
    async def request_tracking(request: Request, call_next):
        request_id = str(uuid.uuid4())
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed = time.perf_counter() - start
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{elapsed:.4f}"
        logger = logging.getLogger("request")
        logger.info(
            "%s %s → %d (%.3fs) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed,
            request_id,
        )
        return response

    # ── Routers ─────────────────────────────────────────────────────
    app.include_router(face_router)

    return app


app = create_app()


# ── CLI entry point ─────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level=settings.LOG_LEVEL,
        reload=False,
        workers=1,  # process pool handles parallelism internally
    )
