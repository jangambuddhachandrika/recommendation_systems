import json
import redis.asyncio as aioredis
from typing import Any, Optional
from shared.config import settings


class RedisCache:
    def __init__(self):
        self._client: Optional[aioredis.Redis] = None

    async def connect(self):
        self._client = aioredis.from_url(
            settings.REDIS_URL,
            db=settings.REDIS_CACHE_DB,
            encoding="utf-8",
            decode_responses=True,
        )

    async def disconnect(self):
        if self._client:
            await self._client.close()

    async def get(self, key: str) -> Optional[Any]:
        if not self._client:
            return None
        raw = await self._client.get(key)
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: Any, ttl: int = None) -> None:
        if not self._client:
            return
        ttl = ttl or settings.CACHE_TTL_SECONDS
        await self._client.setex(key, ttl, json.dumps(value, default=str))

    async def delete(self, key: str) -> None:
        if not self._client:
            return
        await self._client.delete(key)

    async def invalidate_pattern(self, pattern: str) -> None:
        if not self._client:
            return
        keys = await self._client.keys(pattern)
        if keys:
            await self._client.delete(*keys)


cache = RedisCache()
