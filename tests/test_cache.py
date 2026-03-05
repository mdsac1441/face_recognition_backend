"""
Unit tests for the in-memory LRU cache.
"""

import time
import threading

import pytest

from cache.memory_cache import MemoryCache


class TestMemoryCache:
    """Test suite for MemoryCache."""

    def test_set_and_get(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"

    def test_get_missing_key(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        assert cache.get("missing") is None

    def test_has(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        cache.set("k", 42)
        assert cache.has("k") is True
        assert cache.has("nope") is False

    def test_delete(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        cache.set("k", 1)
        assert cache.delete("k") is True
        assert cache.get("k") is None
        assert cache.delete("k") is False

    def test_clear(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        for i in range(5):
            cache.set(f"k{i}", i)
        assert cache.size() == 5
        cache.clear()
        assert cache.size() == 0

    def test_lru_eviction(self):
        cache = MemoryCache(max_size=3, default_ttl=60)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        # Access "a" to make it recently used
        cache.get("a")
        # Adding "d" should evict "b" (LRU)
        cache.set("d", 4)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert cache.get("d") == 4

    def test_ttl_expiry(self):
        cache = MemoryCache(max_size=10, default_ttl=1)
        cache.set("k", "v", ttl=1)
        assert cache.get("k") == "v"
        time.sleep(1.1)
        assert cache.get("k") is None

    def test_overwrite_existing_key(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        cache.set("k", "old")
        cache.set("k", "new")
        assert cache.get("k") == "new"
        assert cache.size() == 1

    def test_stats(self):
        cache = MemoryCache(max_size=10, default_ttl=60)
        cache.set("k", 1)
        cache.get("k")       # hit
        cache.get("missing")  # miss
        stats = cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["size"] == 1

    def test_thread_safety(self):
        cache = MemoryCache(max_size=100, default_ttl=60)
        errors = []

        def writer(start: int):
            try:
                for i in range(start, start + 50):
                    cache.set(f"k{i}", i)
            except Exception as e:
                errors.append(e)

        def reader(start: int):
            try:
                for i in range(start, start + 50):
                    cache.get(f"k{i}")
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(50,)),
            threading.Thread(target=reader, args=(0,)),
            threading.Thread(target=reader, args=(50,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
