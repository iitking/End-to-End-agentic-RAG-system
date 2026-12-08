from collections import OrderedDict
import hashlib
import threading
import time
from typing import Any, Dict, List, Optional
from app.core.config import get_settings
from app.core.logging import logger


class QueryCache:
    """Thread-safe in-memory LRU query cache with ACL partitioning, TTL, and telemetry tracking."""

    def __init__(
        self,
        max_size: int = 500,
        capacity: Optional[int] = None,
        default_ttl_seconds: Optional[int] = None,
    ):
        self.max_size = capacity or max_size
        self.default_ttl = default_ttl_seconds
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._invalidations: int = 0

    def _generate_key(self, query: str, acl_groups: Optional[List[str]], mode: str) -> str:
        norm_q = " ".join(query.lower().strip().split())
        sorted_acl = ",".join(sorted(acl_groups or ["general"]))
        raw = f"{norm_q}::acl:{sorted_acl}::mode:{mode}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, query: str, acl_groups: Optional[List[str]] = None, mode: str = "agentic") -> Optional[Dict[str, Any]]:
        settings = get_settings()
        if not settings.enable_cache:
            return None

        key = self._generate_key(query, acl_groups, mode)
        with self._lock:
            entry = self._cache.get(key)
            if not entry:
                self._misses += 1
                return None

            # Check expiration
            ttl = entry.get("ttl_seconds") or self.default_ttl or settings.cache_ttl_seconds
            if time.time() - entry["timestamp"] > ttl:
                del self._cache[key]
                self._misses += 1
                return None

            # Promote to most-recently-used
            self._cache.move_to_end(key)
            self._hits += 1
            logger.info("Cache hit for query '%s' [key=%s]", query[:40], key[:8])
            return entry["data"]

    def set(
        self,
        query: str,
        data: Dict[str, Any],
        acl_groups: Optional[List[str]] = None,
        mode: str = "agentic",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        if not settings.enable_cache:
            return

        key = self._generate_key(query, acl_groups, mode)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            elif len(self._cache) >= self.max_size:
                # Evict least-recently-used entry
                self._cache.popitem(last=False)
                self._evictions += 1

            self._cache[key] = {
                "timestamp": time.time(),
                "ttl_seconds": ttl_seconds or self.default_ttl or settings.cache_ttl_seconds,
                "data": data,
            }

    def put(
        self,
        query: str,
        data: Dict[str, Any],
        acl_groups: Optional[List[str]] = None,
        mode: str = "agentic",
        ttl_seconds: Optional[int] = None,
    ) -> None:
        """Convenience alias for set()."""
        self.set(query, data, acl_groups=acl_groups, mode=mode, ttl_seconds=ttl_seconds)

    def invalidate_all(self, reason: str = "corpus_updated") -> int:
        """Clears cached entries when the underlying document corpus changes, preserving hit/miss counters."""
        with self._lock:
            count = len(self._cache)
            if count > 0:
                self._cache.clear()
                self._invalidations += count
                logger.info("Invalidated %d cached query entries (reason=%s)", count, reason)
            return count

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0
            self._evictions = 0
            self._invalidations = 0

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            hit_rate = (self._hits / total) if total > 0 else 0.0
            return {
                "total_entries": len(self._cache),
                "max_size": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "invalidations": self._invalidations,
                "hit_rate": round(hit_rate, 4),
            }

    def get_stats(self) -> Dict[str, Any]:
        """Convenience alias for stats()."""
        return self.stats()


# Global Singleton Cache
_cache_instance: Optional[QueryCache] = None


def get_query_cache() -> QueryCache:
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = QueryCache()
    return _cache_instance
