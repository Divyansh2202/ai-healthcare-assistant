"""Redis connection with an in-process fallback.

Redis being unavailable must not take the assistant down -- but it must also
not silently break the booking confirmation gate, which reads from working
memory. So the fallback is a real in-process store (correct for a single
replica, documented as such) rather than a black hole that returns None.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

logger = logging.getLogger(__name__)


class KeyValueStore(Protocol):
    def get(self, key: str) -> str | None: ...
    def set_with_ttl(self, key: str, value: str, ttl_seconds: int) -> None: ...
    def delete(self, key: str) -> None: ...


class InProcessStore(KeyValueStore):
    """Single-replica fallback. Honours TTL so behaviour matches Redis."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float]] = {}

    def get(self, key: str) -> str | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if time.time() > expires_at:
            self._data.pop(key, None)
            return None
        return value

    def set_with_ttl(self, key: str, value: str, ttl_seconds: int) -> None:
        self._data[key] = (value, time.time() + ttl_seconds)

    def delete(self, key: str) -> None:
        self._data.pop(key, None)


class RedisStore(KeyValueStore):
    """Redis, with every operation degrading rather than raising.

    Connecting at startup is not the only way Redis fails -- it can drop
    mid-conversation. A read that raises would 500 the turn, so a failed read
    is treated as a cache miss and a failed write is logged and dropped. The
    consequence is a patient repeating themselves, which is far better than an
    error page, and booking is unaffected because it is idempotent and gated on
    Postgres rather than on this.
    """

    def __init__(self, client) -> None:
        self._client = client

    def get(self, key: str) -> str | None:
        try:
            value = self._client.get(key)
        except Exception as exc:
            logger.warning("memory: read failed (%s); treating as a miss", exc.__class__.__name__)
            return None
        return value.decode() if isinstance(value, bytes) else value

    def set_with_ttl(self, key: str, value: str, ttl_seconds: int) -> None:
        try:
            self._client.set(key, value, ex=ttl_seconds)
        except Exception as exc:
            logger.warning("memory: write failed (%s); state not persisted", exc.__class__.__name__)

    def delete(self, key: str) -> None:
        try:
            self._client.delete(key)
        except Exception as exc:
            logger.warning("memory: delete failed (%s)", exc.__class__.__name__)


_store: KeyValueStore | None = None


def get_store() -> KeyValueStore:
    """Connect once. On failure, fall back loudly rather than silently."""
    global _store
    if _store is not None:
        return _store

    from app.config import settings

    try:
        import redis

        client = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=2)
        client.ping()
        _store = RedisStore(client)
        logger.info("memory: connected to redis")
    except Exception as exc:
        logger.warning(
            "memory: redis unavailable (%s) -- using in-process store. "
            "State will not survive a restart or be shared across replicas.",
            exc.__class__.__name__,
        )
        _store = InProcessStore()
    return _store


def reset_store_for_tests(store: KeyValueStore | None = None) -> None:
    global _store
    _store = store or InProcessStore()
