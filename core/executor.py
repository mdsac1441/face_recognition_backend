"""
Process-pool executor management.

CPU-bound face_recognition calls must NOT run on the event loop.
This module provides a shared ProcessPoolExecutor and a convenience
coroutine to dispatch blocking functions.
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any, Callable, TypeVar

from config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

_executor: ProcessPoolExecutor | None = None


def create_executor() -> ProcessPoolExecutor:
    """Create and return the global process-pool."""
    global _executor
    settings = get_settings()
    _executor = ProcessPoolExecutor(max_workers=settings.MAX_WORKERS)
    logger.info("ProcessPoolExecutor created with %d workers", settings.MAX_WORKERS)
    return _executor


def get_executor() -> ProcessPoolExecutor:
    """Return the global executor, creating it lazily if needed."""
    global _executor
    if _executor is None:
        return create_executor()
    return _executor


def shutdown_executor() -> None:
    """Gracefully shut down the pool."""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=True, cancel_futures=True)
        _executor = None
        logger.info("ProcessPoolExecutor shut down.")


async def run_in_executor(fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """
    Run a blocking *fn* in the process pool and ``await`` the result.

    Example::

        encodings = await run_in_executor(model.encode_faces, image)
    """
    loop = asyncio.get_running_loop()
    executor = get_executor()
    if kwargs:
        fn = partial(fn, **kwargs)
    return await loop.run_in_executor(executor, fn, *args)
