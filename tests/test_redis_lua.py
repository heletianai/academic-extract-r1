"""Real C-Lua 5.1 Redis tests via fakeredis[lua] (lupa), and real Redis when REDIS_URL is set."""
from __future__ import annotations

import asyncio
import json
import os
import uuid

import httpx
import pytest
import pytest_asyncio

from src.serving.app import create_app
from src.serving.cache_ratelimit import (
    RELEASE_LOCK_LUA,
    RENEW_LOCK_LUA,
    SET_CACHE_IF_OWNER_LUA,
    TOKEN_BUCKET_LUA,
    RedisStore,
    make_cache_key,
)
from src.serving.repair_loop import MockFaultBackend

GOOD_OBJ = {
    "task_type": "retrieval",
    "modalities": ["text"],
    "benchmarks": [{"name": "MS MARCO", "metric": "MRR@10", "value": 42.1}],
    "open_source": True,
    "claims_sota": False,
    "method_keywords": ["sparse retrieval", "GRPO", "reranking"],
    "one_line_summary": "Applies GRPO to sparse text retrieval.",
    "limitation_mentioned": None,
}


def _backends() -> list[str]:
    modes = ["fakeredis"]
    if os.environ.get("REDIS_URL"):
        modes.append("real_redis")
    return modes


@pytest_asyncio.fixture(params=_backends())
async def redis_client(request):
    prefix = f"test:{uuid.uuid4().hex[:8]}:"
    if request.param == "fakeredis":
        import fakeredis.aioredis

        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        try:
            yield client, prefix
        finally:
            await client.aclose()
    else:
        import redis.asyncio as aioredis

        client = aioredis.from_url(os.environ["REDIS_URL"], decode_responses=True)
        try:
            yield client, prefix
        finally:
            keys = await client.keys(f"*{prefix}*")
            if keys:
                await client.delete(*keys)
            await client.aclose()


@pytest.mark.asyncio
async def test_lua_lease_acquire_renew_release_and_wrong_owner_rejected(redis_client):
    client, prefix = redis_client
    store = RedisStore(client)
    key = f"{prefix}lease"

    assert await store.ping() is True
    assert await store.acquire_lock(key, "tok-owner", ttl_s=10) is True
    # Another worker cannot steal the active lease
    assert await store.acquire_lock(key, "tok-attacker", ttl_s=10) is False
    # Wrong owner cannot renew
    assert await store.renew_lock(key, "tok-attacker", ttl_s=30) is False
    ttl_before = await client.ttl(f"r1:lock:{key}")
    assert 0 < ttl_before <= 10
    # Owner can renew and extend TTL
    assert await store.renew_lock(key, "tok-owner", ttl_s=30) is True
    assert await client.ttl(f"r1:lock:{key}") > 10
    # Wrong owner cannot release
    await store.release_lock(key, "tok-attacker")
    assert await client.get(f"r1:lock:{key}") == "tok-owner"
    # Direct Lua return values verified
    assert int(await client.eval(RENEW_LOCK_LUA, 1, f"r1:lock:{key}", "tok-attacker", 30)) == 0
    assert int(await client.eval(RELEASE_LOCK_LUA, 1, f"r1:lock:{key}", "tok-attacker")) == 0
    assert int(await client.eval(RELEASE_LOCK_LUA, 1, f"r1:lock:{key}", "tok-owner")) == 1
    assert await client.get(f"r1:lock:{key}") is None
    # Releasing missing key returns 0
    assert int(await client.eval(RELEASE_LOCK_LUA, 1, f"r1:lock:{key}", "tok-owner")) == 0


@pytest.mark.asyncio
async def test_lua_expired_lease_takeover_blocks_stale_owner(redis_client):
    client, prefix = redis_client
    store = RedisStore(client)
    key = f"{prefix}takeover"

    assert await store.acquire_lock(key, "tok-a", ttl_s=1) is True
    await asyncio.sleep(1.15)
    # Expired lease can be taken over by worker B
    assert await store.acquire_lock(key, "tok-b", ttl_s=15) is True
    # Stale worker A cannot renew, write cache, or release worker B's lease
    assert await store.renew_lock(key, "tok-a", ttl_s=30) is False
    stale_ok = await store.set_cache_if_owner(key, {"status": "VALID", "owner": "a"}, "tok-a", ttl_s=60)
    assert stale_ok is False
    assert await store.get_cache(key) is None
    await store.release_lock(key, "tok-a")
    assert await client.get(f"r1:lock:{key}") == "tok-b"
    # Worker B commits atomically via SET_CACHE_IF_OWNER_LUA
    b_ok = await store.set_cache_if_owner(key, {"status": "VALID", "owner": "b"}, "tok-b", ttl_s=60)
    assert b_ok is True
    cached = await store.get_cache(key)
    assert cached == {"status": "VALID", "owner": "b"}
    assert await client.ttl(key) > 0
    await store.release_lock(key, "tok-b")


@pytest.mark.asyncio
async def test_lua_set_cache_if_owner_direct_contract(redis_client):
    client, prefix = redis_client
    lock_key = f"r1:lock:{prefix}direct"
    cache_key = f"{prefix}direct"
    await client.set(lock_key, "tok-good", ex=20)
    payload = json.dumps({"status": "VALID", "v": 1})
    assert int(await client.eval(SET_CACHE_IF_OWNER_LUA, 2, lock_key, cache_key, "tok-bad", payload, 30)) == 0
    assert await client.get(cache_key) is None
    assert int(await client.eval(SET_CACHE_IF_OWNER_LUA, 2, lock_key, cache_key, "tok-good", payload, 30)) == 1
    assert json.loads(await client.get(cache_key)) == {"status": "VALID", "v": 1}


@pytest.mark.asyncio
async def test_lua_token_bucket_burst_exhaustion_refill_and_clock_skew(redis_client):
    client, prefix = redis_client
    bucket = f"r1:rl:{prefix}bucket"
    # Burst 3 tokens at t=1000.0 with refill 2/sec
    r1 = await client.eval(TOKEN_BUCKET_LUA, 1, bucket, 3, 2, 1000.0, 1, 60)
    r2 = await client.eval(TOKEN_BUCKET_LUA, 1, bucket, 3, 2, 1000.0, 1, 60)
    r3 = await client.eval(TOKEN_BUCKET_LUA, 1, bucket, 3, 2, 1000.0, 1, 60)
    assert [int(x) for x in r1] == [1, 0]
    assert [int(x) for x in r2] == [1, 0]
    assert [int(x) for x in r3] == [1, 0]
    # 4th immediately exhausted -> wait 500ms
    r4 = await client.eval(TOKEN_BUCKET_LUA, 1, bucket, 3, 2, 1000.0, 1, 60)
    assert int(r4[0]) == 0 and int(r4[1]) == 500
    assert await client.ttl(bucket) > 0
    # Clock skew backwards must not drain or grant free tokens
    r_skew = await client.eval(TOKEN_BUCKET_LUA, 1, bucket, 3, 2, 995.0, 1, 60)
    assert int(r_skew[0]) == 0 and int(r_skew[1]) == 500
    # Advance 0.5s -> 1 token refilled
    r_refill = await client.eval(TOKEN_BUCKET_LUA, 1, bucket, 3, 2, 1000.5, 1, 60)
    assert [int(x) for x in r_refill] == [1, 0]
    # End-to-end RedisStore.allow_request with real monotonic wait
    store = RedisStore(client)
    rl_id = f"{prefix}live"
    assert (await store.allow_request(rl_id, 1.0, 20.0))[0] is True
    denied, retry_s = await store.allow_request(rl_id, 1.0, 20.0)
    assert denied is False and retry_s > 0
    await asyncio.sleep(0.08)
    assert (await store.allow_request(rl_id, 1.0, 20.0))[0] is True


@pytest.mark.asyncio
async def test_redis_degraded_non_caching_and_index_version_isolation(redis_client):
    client, prefix = redis_client
    store = RedisStore(client)
    k_deg = f"{prefix}deg"
    await store.set_cache(k_deg, {"status": "DEGRADED", "extraction": None}, ttl_s=60)
    assert await store.get_cache(k_deg) is None
    await store.acquire_lock(k_deg, "tok", ttl_s=10)
    assert await store.set_cache_if_owner(k_deg, {"status": "DEGRADED", "extraction": None}, "tok", ttl_s=60) is False
    assert await store.get_cache(k_deg) is None

    k_v1 = make_cache_key("m1", "multiturn", "Paper T", "Abs A", retrieval_index_version=f"{prefix}idx-v1", max_turns=3)
    k_v2 = make_cache_key("m1", "multiturn", "Paper T", "Abs A", retrieval_index_version=f"{prefix}idx-v2", max_turns=3)
    assert k_v1.startswith("r1:extract:v2:") and k_v2.startswith("r1:extract:v2:")
    assert k_v1 != k_v2
    await store.set_cache(k_v1, {"status": "VALID", "extraction": GOOD_OBJ, "ver": 1}, ttl_s=60)
    assert (await store.get_cache(k_v1))["ver"] == 1
    assert await store.get_cache(k_v2) is None

    # End-to-end app caching with RedisStore
    be = MockFaultBackend([json.dumps(GOOD_OBJ)])
    app = create_app(backend=be, store=store, model_id=f"{prefix}m", retrieval_index_version="idx-1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        r1 = await ac.post("/v1/extract", json={"title": f"{prefix}T", "abstract": "A"})
        r2 = await ac.post("/v1/extract", json={"title": f"{prefix}T", "abstract": "A"})
        h = await ac.get("/health")
    assert r1.json()["cached"] is False and r2.json()["cached"] is True
    assert h.status_code == 200 and h.json()["redis_ok"] is True and h.json()["model_id"] == f"{prefix}m"
