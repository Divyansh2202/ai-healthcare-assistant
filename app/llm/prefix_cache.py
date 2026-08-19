"""Explicit prompt-prefix caching.

The system prompt plus the tool declarations are ~3k tokens that are byte-identical
on every single request. Provider-side caching bills those at roughly a 90% discount.

Gemini offers two mechanisms:

  implicit  automatic, but only above an undocumented token threshold that this
            workload's prefix does not reliably clear -- observed cached_tokens
            of 0 across every live turn.
  explicit  a named cached-content object you create and then reference. This
            module uses that.

Explicit caching is NOT available on free-tier API keys: cache creation returns
429 TotalCachedContentStorageTokensPerModelFreeTier. That is an account quota,
not an error in the request, so this module treats it as "caching is off for
this key", logs once, and never retries. The application behaves identically
either way -- it just pays full price for the prefix.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 1800
# Refresh a little before expiry so a request never lands on a just-expired cache.
REFRESH_MARGIN_SECONDS = 120


class PrefixCache:
    """One cached-content object per (model, prefix). Best effort throughout."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._entries: dict[str, tuple[str, float]] = {}   # key -> (cache_name, expires_at)
        self._unavailable: set[str] = set()                # models known to reject caching

    @staticmethod
    def _key(model: str, system_prompt: str, tools_repr: str) -> str:
        digest = hashlib.sha256(f"{system_prompt}|{tools_repr}".encode()).hexdigest()[:16]
        return f"{model}:{digest}"

    async def get_or_create(
        self, *, model: str, system_prompt: str, tools: list[Any] | None
    ) -> str | None:
        """Return a cached-content name, or None if caching is unavailable.

        None is a normal outcome, not a failure: the caller simply sends the
        prefix inline as it would have anyway.
        """
        if model in self._unavailable:
            return None

        key = self._key(model, system_prompt, repr(tools))
        entry = self._entries.get(key)
        if entry is not None:
            name, expires_at = entry
            if time.time() < expires_at - REFRESH_MARGIN_SECONDS:
                return name
            self._entries.pop(key, None)

        try:
            from google.genai import types

            cache = await self._client.aio.caches.create(
                model=model,
                config=types.CreateCachedContentConfig(
                    system_instruction=system_prompt,
                    tools=tools,
                    ttl=f"{CACHE_TTL_SECONDS}s",
                    display_name="healthcare-assistant-prefix",
                ),
            )
        except Exception as exc:  # noqa: BLE001
            # Free-tier keys have a cache storage quota of zero. Marking the
            # model unavailable stops us paying a failed API call per turn.
            self._unavailable.add(model)
            logger.info(
                "prefix caching unavailable for %s (%s); prefix will be sent inline. "
                "This is expected on free-tier keys.",
                model, exc.__class__.__name__,
            )
            return None

        self._entries[key] = (cache.name, time.time() + CACHE_TTL_SECONDS)
        tokens = getattr(getattr(cache, "usage_metadata", None), "total_token_count", "?")
        logger.info("prefix cache created for %s (%s tokens)", model, tokens)
        return cache.name
