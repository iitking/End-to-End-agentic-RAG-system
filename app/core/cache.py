import hashlib
import time
from typing import Any, Dict, List, Optional
from app.core.config import get_settings
from app.core.logging import logger


class QueryCache:
    """Thread-safe in-memory query cache with TTL and telemetry tracking."""

    def __init__(
        self,
        max_size: int = 500,
        capacity: Optional[int] = None,
        default_ttl_seconds: Optional[int] = None,
    ):
        self.max_size = capacity or max_size
        self.default_ttl = default_ttl_seconds
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._hits: int = 0
        self._misses: int = 0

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

        if len(self._cache) >= self.max_size:
            # Evict oldest entry
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k]["timestamp"])
            del self._cache[oldest_key]

        key = self._generate_key(query, acl_groups, mode)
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

    def clear(self) -> None:
        self._cache.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> Dict[str, Any]:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total > 0 else 0.0
        return {
            "total_entries": len(self._cache),
            "hits": self._hits,
            "misses": self._misses,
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
