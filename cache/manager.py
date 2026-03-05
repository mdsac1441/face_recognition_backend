"""
CacheManager — facade that creates the right cache backend at startup.

If REDIS_URL is set → Redis cache.
Otherwise           → in-memory LRU cache.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

import numpy as np

from cache.base import BaseCache
from cache.memory_cache import MemoryCache
from config import Settings

logger = logging.getLogger(__name__)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy arrays (for Redis serialisation)."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {"__ndarray__": True, "data": obj.tolist(), "dtype": str(obj.dtype)}
        return super().default(obj)


def numpy_decoder(dct: dict) -> Any:
    if "__ndarray__" in dct:
        return np.array(dct["data"], dtype=dct["dtype"])
    return dct


class RedisCacheAdapter(BaseCache):
    """Thin wrapper around redis-py that serialises values as JSON."""

    def __init__(self, url: str, default_ttl: int = 3600) -> None:
        import redis
        self._client = redis.from_url(url, decode_responses=True)
        self._default_ttl = default_ttl
        logger.info("Redis cache connected: %s", url)

    def get(self, key: str) -> Optional[Any]:
        raw = self._client.get(key)
        if raw is None:
            return None
        return json.loads(raw, object_hook=numpy_decoder)

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        effective_ttl = ttl if ttl is not None else self._default_ttl
        serialized = json.dumps(value, cls=NumpyEncoder)
        if effective_ttl > 0:
            self._client.setex(key, effective_ttl, serialized)
        else:
            self._client.set(key, serialized)

    def delete(self, key: str) -> bool:
        return bool(self._client.delete(key))

    def clear(self) -> None:
        self._client.flushdb()

    def has(self, key: str) -> bool:
        return bool(self._client.exists(key))

    def size(self) -> int:
        return self._client.dbsize()


class CacheManager:
    """Factory + singleton accessor for the active cache backend."""

    _instance: Optional[BaseCache] = None

    @classmethod
    def initialize(cls, settings: Settings) -> BaseCache:
        if settings.REDIS_URL:
            cls._instance = RedisCacheAdapter(
                url=settings.REDIS_URL,
                default_ttl=settings.CACHE_TTL,
            )
        else:
            cls._instance = MemoryCache(
                max_size=settings.CACHE_MAX_SIZE,
                default_ttl=settings.CACHE_TTL,
            )
            logger.info(
                "In-memory LRU cache initialized (max_size=%d, ttl=%ds)",
                settings.CACHE_MAX_SIZE,
                settings.CACHE_TTL,
            )
        return cls._instance

    @classmethod
    def get_cache(cls) -> BaseCache:
        if cls._instance is None:
            raise RuntimeError("CacheManager not initialized. Call initialize() first.")
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        if cls._instance:
            cls._instance.clear()
        cls._instance = None
