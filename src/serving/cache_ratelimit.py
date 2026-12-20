"""Content-hash cache (v2), bounded stampede locks, and atomic Lua token-bucket rate limiter."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import OrderedDict
from typing import Any

from src.schema_model import SOFT_VIOLATION, VALID

CACHEABLE_STATUSES = frozenset({VALID, SOFT_VIOLATION})
TOKEN_BUCKET_LUA = (
    "local cap,rate,now,cost,ttl=tonumber(ARGV[1]),tonumber(ARGV[2]),tonumber(ARGV[3]),tonumber(ARGV[4]),tonumber(ARGV[5])\n"
    "local d=redis.call('HMGET',KEYS[1],'tokens','ts'); local t,ts=tonumber(d[1]),tonumber(d[2])\n"
    "if t==nil or ts==nil then t,ts=cap,now end; local eff=math.max(now,ts); t=math.min(cap,t+(eff-ts)*rate)\n"
    "local ok,ms=0,0; if t>=cost then t,ok=t-cost,1 else ms=math.ceil(((cost-t)/rate)*1000) end\n"
    "redis.call('HSET',KEYS[1],'tokens',t,'ts',eff); redis.call('EXPIRE',KEYS[1],ttl); return {ok,ms}"
)
RELEASE_LOCK_LUA = "if redis.call('GET',KEYS[1])==ARGV[1] then return redis.call('DEL',KEYS[1]) else return 0 end"
RENEW_LOCK_LUA = "if redis.call('GET',KEYS[1])==ARGV[1] then return redis.call('EXPIRE',KEYS[1],tonumber(ARGV[2])) else return 0 end"
SET_CACHE_IF_OWNER_LUA = (
    "if redis.call('GET',KEYS[1])==ARGV[1] then redis.call('SET',KEYS[2],ARGV[2],'EX',tonumber(ARGV[3])); return 1 else return 0 end"
)


def compute_index_version(index: Any | None) -> str:
    """Compute a deterministic short digest for a retrieval index corpus."""
    if index is None:
        return "none"
    explicit = getattr(index, "version", None)
    if isinstance(explicit, str) and explicit:
        return explicit
    docs = getattr(index, "docs", None)
    if not docs:
        return "empty"
    h = hashlib.sha256()
    for d in docs:
        entry = json.dumps(
            [d.get("id", ""), d.get("title", ""), d.get("abstract", "")],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        h.update(entry.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def make_cache_key(
    model_id: str,
    mode: str,
    title: str,
    abstract: str,
    *,
    paper_id: str | None = None,
    max_repairs: int | None = None,
    allow_fallback: bool | None = None,
    retrieval_index_version: str | None = None,
    max_turns: int | None = None,
) -> str:
    parts: list[Any] = [
        model_id,
        mode,
        title,
        abstract,
        {
            "paper_id": paper_id if mode == "multiturn" else None,
            "max_repairs": max_repairs,
            "allow_fallback": allow_fallback,
            "retrieval_index_version": retrieval_index_version if retrieval_index_version is not None else "none",
            "max_turns": max_turns if mode == "multiturn" else None,
        },
    ]
    raw = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return "r1:extract:v2:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


class InMemoryStore:
    mode = "memory_fallback"

    def __init__(self, max_entries: int = 512, max_locks: int | None = None):
        self._max = max_entries
        self._max_locks = max_locks if max_locks is not None else max(64, max_entries * 4)
        self._cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._locks: OrderedDict[str, tuple[str, float]] = OrderedDict()

    def _prune_expired_locks(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._locks.items() if now >= exp]
        for k in expired:
            self._locks.pop(k, None)

    async def get_cache(self, key: str) -> dict[str, Any] | None:
        item = self._cache.get(key)
        if not item or time.monotonic() >= item[0]:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return dict(item[1])

    async def set_cache(self, key: str, payload: dict[str, Any], ttl_s: int = 3600) -> None:
        if payload.get("status") not in CACHEABLE_STATUSES:
            return
        self._cache[key] = (time.monotonic() + ttl_s, dict(payload))
        self._cache.move_to_end(key)
        while len(self._cache) > self._max:
            self._cache.popitem(last=False)

    async def set_cache_if_owner(self, key: str, payload: dict[str, Any], token: str, ttl_s: int = 3600) -> bool:
        if payload.get("status") not in CACHEABLE_STATUSES:
            return False
        now, cur = time.monotonic(), self._locks.get(key)
        if not cur or cur[0] != token or now >= cur[1]:
            if cur and now >= cur[1]:
                self._locks.pop(key, None)
            return False
        await self.set_cache(key, payload, ttl_s)
        return True

    async def acquire_lock(self, key: str, token: str, ttl_s: int = 30) -> bool:
        now, cur = time.monotonic(), self._locks.get(key)
        if cur is not None:
            if now < cur[1]:
                return False
            self._locks.pop(key, None)
        if len(self._locks) >= self._max_locks:
            self._prune_expired_locks(now)
            if len(self._locks) >= self._max_locks:
                return False
        self._locks[key] = (token, now + ttl_s)
        self._locks.move_to_end(key)
        return True

    async def renew_lock(self, key: str, token: str, ttl_s: int = 30) -> bool:
        now, cur = time.monotonic(), self._locks.get(key)
        if not cur or cur[0] != token or now >= cur[1]:
            if cur and now >= cur[1]:
                self._locks.pop(key, None)
            return False
        self._locks[key] = (token, now + ttl_s)
        self._locks.move_to_end(key)
        return True

    async def release_lock(self, key: str, token: str) -> None:
        cur = self._locks.get(key)
        if cur and cur[0] == token:
            self._locks.pop(key, None)

    async def allow_request(self, client_key: str, capacity: float, refill_per_s: float) -> tuple[bool, float]:
        if not (math.isfinite(capacity) and math.isfinite(refill_per_s) and capacity >= 1.0 and refill_per_s > 0.0):
            return False, 60.0
        now = time.monotonic()
        t, ts = self._buckets.get(client_key, (capacity, now))
        eff = max(now, ts)
        t = min(capacity, t + (eff - ts) * refill_per_s)
        allowed = t >= 1.0
        self._buckets[client_key] = (t - 1.0 if allowed else t, eff)
        self._buckets.move_to_end(client_key)
        max_buckets = max(64, self._max * 4)
        while len(self._buckets) > max_buckets:
            self._buckets.popitem(last=False)
        if allowed:
            return True, 0.0
        return False, max(0.001, round((1.0 - t) / refill_per_s, 3))

    async def ping(self) -> bool:
        return True


class RedisStore:
    mode = "redis"

    def __init__(self, client: Any):
        self.client = client

    async def get_cache(self, key: str) -> dict[str, Any] | None:
        raw = await self.client.get(key)
        return json.loads(raw) if raw else None

    async def set_cache(self, key: str, payload: dict[str, Any], ttl_s: int = 3600) -> None:
        if payload.get("status") in CACHEABLE_STATUSES:
            await self.client.set(key, json.dumps(payload, ensure_ascii=False), ex=ttl_s)

    async def set_cache_if_owner(self, key: str, payload: dict[str, Any], token: str, ttl_s: int = 3600) -> bool:
        if payload.get("status") not in CACHEABLE_STATUSES:
            return False
        res = await self.client.eval(
            SET_CACHE_IF_OWNER_LUA, 2, f"r1:lock:{key}", key, token, json.dumps(payload, ensure_ascii=False), ttl_s
        )
        return bool(int(res))

    async def acquire_lock(self, key: str, token: str, ttl_s: int = 30) -> bool:
        return bool(await self.client.set(f"r1:lock:{key}", token, nx=True, ex=ttl_s))

    async def renew_lock(self, key: str, token: str, ttl_s: int = 30) -> bool:
        return bool(int(await self.client.eval(RENEW_LOCK_LUA, 1, f"r1:lock:{key}", token, ttl_s)))

    async def release_lock(self, key: str, token: str) -> None:
        await self.client.eval(RELEASE_LOCK_LUA, 1, f"r1:lock:{key}", token)

    async def allow_request(self, client_key: str, capacity: float, refill_per_s: float) -> tuple[bool, float]:
        if not (math.isfinite(capacity) and math.isfinite(refill_per_s) and capacity >= 1.0 and refill_per_s > 0.0):
            return False, 60.0
        ttl = max(60, math.ceil(capacity / refill_per_s) * 2)
        now_fn = getattr(time, "time", time.monotonic)
        ok, ms = await self.client.eval(TOKEN_BUCKET_LUA, 1, f"r1:rl:{client_key}", capacity, refill_per_s, now_fn(), 1, ttl)
        return bool(int(ok)), round(int(ms) / 1000.0, 3)

    async def ping(self) -> bool:
        return bool(await self.client.ping())

    async def aclose(self) -> None:
        close_fn = getattr(self.client, "aclose", None) or getattr(self.client, "close", None)
        if close_fn is not None:
            res = close_fn()
            if hasattr(res, "__await__"):
                await res


def build_store(redis_url: str | None = None) -> InMemoryStore | RedisStore:
    url = redis_url if redis_url is not None else os.environ.get("REDIS_URL")
    if not url:
        return InMemoryStore()
    import redis.asyncio as aioredis
    return RedisStore(aioredis.from_url(url, decode_responses=True, socket_connect_timeout=2.0, socket_timeout=2.0))
