from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Deque, Dict, Optional, Tuple
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import get_settings
from app.core.logging import logger


@dataclass
class RateLimitDecision:
    """Result of a rate limit check for a client and tier."""

    allowed: bool
    limit: int
    remaining: int
    reset_after_seconds: int
    tier: str


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter with per-tier quotas."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._lock = threading.RLock()
        self._buckets: Dict[str, Deque[float]] = {}
        self._allowed_count = 0
        self._blocked_count = 0

    def _get_limit_for_tier(self, tier: str) -> int:
        settings = get_settings()
        tier_map = {
            "chat": settings.rate_limit_chat_per_minute,
            "ingest": settings.rate_limit_ingest_per_minute,
            "eval": settings.rate_limit_eval_per_minute,
            "default": settings.rate_limit_requests_per_minute,
        }
        return tier_map.get(tier, settings.rate_limit_requests_per_minute)

    def check(
        self,
        client_id: str,
        tier: str = "default",
        limit_override: Optional[int] = None,
    ) -> RateLimitDecision:
        settings = get_settings()
        limit = limit_override if limit_override is not None else self._get_limit_for_tier(tier)

        if not settings.enable_rate_limiting:
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=limit,
                reset_after_seconds=0,
                tier=tier,
            )

        now = time.time()
        cutoff = now - self.window_seconds
        bucket_key = f"{tier}:{client_id}"

        with self._lock:
            dq = self._buckets.setdefault(bucket_key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                oldest = dq[0]
                reset_after = max(1, int((oldest + self.window_seconds) - now) + 1)
                self._blocked_count += 1
                logger.warning("Rate limit exceeded for client='%s' tier='%s' (%d/%d)", client_id, tier, len(dq), limit)
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_after_seconds=reset_after,
                    tier=tier,
                )

            dq.append(now)
            remaining = max(0, limit - len(dq))
            reset_after = max(1, int((dq[0] + self.window_seconds) - now) + 1)
            self._allowed_count += 1
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_after_seconds=reset_after,
                tier=tier,
            )

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._allowed_count = 0
            self._blocked_count = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "active_buckets": len(self._buckets),
                "allowed_requests": self._allowed_count,
                "blocked_requests": self._blocked_count,
                "window_seconds": self.window_seconds,
            }


_rate_limiter_instance: Optional[SlidingWindowRateLimiter] = None


def get_rate_limiter() -> SlidingWindowRateLimiter:
    global _rate_limiter_instance
    if _rate_limiter_instance is None:
        _rate_limiter_instance = SlidingWindowRateLimiter()
    return _rate_limiter_instance


def resolve_tier_for_path(path: str) -> Optional[str]:
    """Maps request paths to rate-limit tiers, or None if exempt."""
    exempt_prefixes = ("/health", "/metrics", "/static", "/docs", "/openapi.json", "/redoc")
    if path == "/" or path.startswith(exempt_prefixes):
        return None
    if path.startswith("/v1/chat") or path == "/chat":
        return "chat"
    if path.startswith("/v1/ingest") or path.startswith("/documents"):
        return "ingest"
    if path.startswith("/v1/eval") or path == "/evaluate":
        return "eval"
    return "default"


def extract_client_id(request: Request) -> str:
    """Identifies caller via API key header, forwarded IP, or socket host."""
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return f"key:{api_key[:16]}"
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class RateLimitMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware enforcing per-tier sliding-window rate limits with standard headers."""

    async def dispatch(self, request: Request, call_next):
        tier = resolve_tier_for_path(request.url.path)
        if tier is None:
            return await call_next(request)

        limiter = get_rate_limiter()
        client_id = extract_client_id(request)
        decision = limiter.check(client_id=client_id, tier=tier)

        if not decision.allowed:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": f"Rate limit exceeded for '{tier}' tier. Try again in {decision.reset_after_seconds}s.",
                    "tier": tier,
                    "limit": decision.limit,
                    "retry_after_seconds": decision.reset_after_seconds,
                },
                headers={
                    "Retry-After": str(decision.reset_after_seconds),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(decision.reset_after_seconds),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        response.headers["X-RateLimit-Reset"] = str(decision.reset_after_seconds)
        return response
