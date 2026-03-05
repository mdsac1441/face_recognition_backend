# Face Recognition Service

High-performance, modular face recognition API built with **FastAPI** and the `face_recognition` library.

## Features

- **CPU / GPU switching** via `DEVICE` env var (`hog` vs `cnn` detector)
- **Pluggable model backends** — add new models with `@register_model("name")`
- **LRU in-memory cache** with TTL (optional Redis backend)
- **Process-pool executor** for CPU-bound work — event loop stays free
- **Async-first** FastAPI with request tracking, CORS, and structured logging

## Quick Start

```bash
# 1. Clone & enter
cd face_recognition_backend

# 2. Create venv & install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Copy env
cp .env.example .env

# 4. Run
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

## Docker

```bash
# CPU
docker compose up --build

# GPU (requires dlib compiled with CUDA)
DEVICE=gpu docker compose up --build
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/api/v1/health` | Service health + model info |
| `POST` | `/api/v1/detect` | Detect faces → bounding boxes |
| `POST` | `/api/v1/encode` | Compute face encodings (base64) |
| `POST` | `/api/v1/compare` | Compare two face images |
| `POST` | `/api/v1/identify` | 1-to-N identification against a gallery |

## Configuration

All settings via environment variables (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `DEVICE` | `cpu` | `cpu` or `gpu` |
| `MODEL_NAME` | `face_recognition` | Active model backend |
| `MAX_WORKERS` | `4` | Process-pool size |
| `CACHE_TTL` | `3600` | Cache TTL (seconds) |
| `CACHE_MAX_SIZE` | `1024` | Max LRU cache items |
| `REDIS_URL` | `""` | Redis URL (enables Redis cache) |
| `MAX_IMAGE_SIZE` | `10485760` | Max upload size (bytes) |

## Adding a New Model

```python
from models.base import BaseFaceModel, ModelCapability
from models.registry import register_model

@register_model("my_custom_model")
class MyCustomModel(BaseFaceModel):
    @property
    def name(self) -> str:
        return "my_custom_model"

    @property
    def capabilities(self) -> ModelCapability:
        return ModelCapability.DETECT | ModelCapability.ENCODE

    def initialize(self, device: str = "cpu") -> None:
        # Load weights, create sessions, etc.
        ...

    def detect_faces(self, image):
        ...

    def encode_faces(self, image, known_locations=None):
        ...

    def compare_faces(self, target, candidates, tolerance=0.6):
        ...
```

Then set `MODEL_NAME=my_custom_model` in your `.env`.

## Tests

```bash
pip install pytest httpx
python -m pytest tests/ -v
```

## Project Structure

```
face_recognition_backend/
├── main.py              # App factory + lifespan
├── config.py            # Pydantic settings
├── models/
│   ├── base.py          # Abstract base class
│   ├── registry.py      # Model registry
│   └── face_rec_model.py# face_recognition adapter
├── cache/
│   ├── base.py          # Abstract cache
│   ├── memory_cache.py  # LRU + TTL cache
│   └── manager.py       # Cache factory (memory / Redis)
├── core/
│   ├── executor.py      # ProcessPoolExecutor
│   └── image_utils.py   # Load, validate, hash images
├── services/
│   └── face_service.py  # Business logic
├── api/
│   ├── routes.py        # FastAPI endpoints
│   ├── schemas.py       # Pydantic models
│   └── dependencies.py  # DI providers
├── tests/
│   ├── test_api.py
│   ├── test_cache.py
│   └── test_models.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```
