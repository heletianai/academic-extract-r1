"""Content-hash cache, stampede lock, and atomic Lua token-bucket rate limiter."""
from __future__ import annotations

import hashlib, json, os, time
from collections import OrderedDict
from typing import Any
from src.schema_model import SOFT_VIOLATION, VALID

CACHEABLE_STATUSES = frozenset({VALID, SOFT_VIOLATION})
TOKEN_BUCKET_LUA = (
    "local cap,rate,now,cost,ttl=tonumber(ARGV[1]),tonumber(ARGV[2]),tonumber(ARGV[3]),tonumber(ARGV[4]),tonumber(ARGV[5])\n"
    "local d=redis.call('HMGET',KEYS[1],'tokens','ts'); local t,ts=tonumber(d[1]),tonumber(d[2])\n"
    "if t==nil then t,ts=cap,now end; t=math.min(cap,t+math.max(0,now-ts)*rate)\n"
    "local ok,ms=0,0; if t>=cost then t,ok=t-cost,1 else ms=math.ceil(((cost-t)/rate)*1000) end\n"
    "redis.call('HSET',KEYS[1],'tokens',t,'ts',now); redis.call('EXPIRE',KEYS[1],ttl); return {ok,ms}"
)
RELEASE_LOCK_LUA = "if redis.call('GET',KEYS[1])==ARGV[1] then return redis.call('DEL',KEYS[1]) else return 0 end"
make_cache_key = lambda m, mode, t, a: "r1:extract:v1:" + hashlib.sha256(f"{m}|{mode}|{t}|{a}".encode()).hexdigest()

class InMemoryStore:
    mode = "memory_fallback"
    def __init__(self, max_entries: int = 512):
        self._max, self._cache, self._buckets, self._locks = max_entries, OrderedDict(), {}, {}
    async def get_cache(self, key: str) -> dict[str, Any] | None:
        item = self._cache.get(key)
        if not item or time.monotonic() >= item[0]: self._cache.pop(key, None); return None
        self._cache.move_to_end(key); return dict(item[1])
    async def set_cache(self, key: str, payload: dict[str, Any], ttl_s: int = 3600) -> None:
        if payload.get("status") not in CACHEABLE_STATUSES: return
        self._cache[key] = (time.monotonic() + ttl_s, dict(payload)); self._cache.move_to_end(key)
        while len(self._cache) > self._max: self._cache.popitem(last=False)
    async def acquire_lock(self, key: str, token: str, ttl_s: int = 30) -> bool:
        now, cur = time.monotonic(), self._locks.get(key)
        if cur and now < cur[1]: return False
        self._locks[key] = (token, now + ttl_s); return True
    async def release_lock(self, key: str, token: str) -> None:
        if (cur := self._locks.get(key)) and cur[0] == token: self._locks.pop(key, None)
    async def allow_request(self, client_key: str, capacity: float, refill_per_s: float) -> tuple[bool, float]:
        now = time.monotonic()
        t, ts = self._buckets.get(client_key, (capacity, now))
        t = min(capacity, t + max(0.0, now - ts) * refill_per_s)
        if t >= 1.0: self._buckets[client_key] = (t - 1.0, now); return True, 0.0
        self._buckets[client_key] = (t, now); return False, round((1.0 - t) / max(refill_per_s, 1e-6), 3)
    async def ping(self) -> bool: return True

class RedisStore:
    mode = "redis"
    def __init__(self, client: Any): self.client = client
    async def get_cache(self, key: str) -> dict[str, Any] | None:
        raw = await self.client.get(key); return json.loads(raw) if raw else None
    async def set_cache(self, key: str, payload: dict[str, Any], ttl_s: int = 3600) -> None:
        if payload.get("status") in CACHEABLE_STATUSES: await self.client.set(key, json.dumps(payload, ensure_ascii=False), ex=ttl_s)
    async def acquire_lock(self, key: str, token: str, ttl_s: int = 30) -> bool:
        return bool(await self.client.set(f"r1:lock:{key}", token, nx=True, ex=ttl_s))
    async def release_lock(self, key: str, token: str) -> None:
        await self.client.eval(RELEASE_LOCK_LUA, 1, f"r1:lock:{key}", token)
    async def allow_request(self, client_key: str, capacity: float, refill_per_s: float) -> tuple[bool, float]:
        ttl = max(60, int(capacity / max(refill_per_s, 0.01)) * 2)
        ok, ms = await self.client.eval(TOKEN_BUCKET_LUA, 1, f"r1:rl:{client_key}", capacity, refill_per_s, time.time(), 1, ttl)
        return bool(int(ok)), round(int(ms) / 1000.0, 3)
    async def ping(self) -> bool: return bool(await self.client.ping())

def build_store(redis_url: str | None = None) -> InMemoryStore | RedisStore:
    url = redis_url if redis_url is not None else os.environ.get("REDIS_URL")
    if not url: return InMemoryStore()
    import redis.asyncio as aioredis
    return RedisStore(aioredis.from_url(url, decode_responses=True))
