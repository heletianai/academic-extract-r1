"""Comprehensive offline tests for src/serving/ (repair loop, cache/Lua RL, SSE, cancel, gate)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from src.retrieval.bm25_index import BM25Index
from src.serving.app import create_app
from src.serving.cache_ratelimit import (
    RELEASE_LOCK_LUA,
    RENEW_LOCK_LUA,
    SET_CACHE_IF_OWNER_LUA,
    TOKEN_BUCKET_LUA,
    InMemoryStore,
    RedisStore,
    make_cache_key,
)
from src.serving.regression_eval import run_regression_gate
from src.serving.repair_loop import (
    ExtractRequest,
    MockFaultBackend,
    OpenAICompatBackend,
    redact_trace,
    run_repair_loop,
)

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
GOOD_JSON = json.dumps(GOOD_OBJ)


@pytest.fixture(autouse=True)
def _isolate_offline_serving_env(monkeypatch):
    """Keep offline serving tests isolated from CI REDIS_URL."""
    monkeypatch.delenv("REDIS_URL", raising=False)


@pytest.mark.asyncio
async def test_first_pass_valid_and_cache_hit():
    backend = MockFaultBackend([GOOD_JSON])
    api = create_app(backend=backend, model_id="m-test")
    payload = {"title": "Paper A", "abstract": "Abstract A with benchmark."}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        r1 = await client.post("/v1/extract", json=payload)
        r2 = await client.post("/v1/extract", json=payload)
        h = await client.get("/health")
        m = await client.get("/metrics")

    b1, b2 = r1.json(), r2.json()
    assert r1.status_code == 200 and r2.status_code == 200
    assert b1["status"] == "VALID" and b1["cached"] is False and b1["attempts"] == 1
    assert b2["status"] == "VALID" and b2["cached"] is True
    assert b2["extraction"] == GOOD_OBJ
    assert len(backend.calls) == 1
    assert h.json()["status"] == "ok" and h.json()["mode"] == "memory_fallback"
    mj = m.json()
    assert mj["total_requests"] == 2 and mj["cache_hits"] == 1 and mj["compute_requests"] == 1
    assert mj["cache_hit_rate"] == 0.5 and mj["first_pass_valid_rate"] == 1.0
    assert h.json()["model_id"] == "m-test"


@pytest.mark.asyncio
async def test_degraded_never_cached():
    store = InMemoryStore()
    ckey = make_cache_key("m1", "single", "T", "A")
    await store.set_cache(ckey, {"status": "DEGRADED", "extraction": None})
    assert await store.get_cache(ckey) is None

    backend = MockFaultBackend(["not-json", GOOD_JSON])
    api = create_app(backend=backend, store=store)
    payload = {"title": "Paper Deg", "abstract": "First fails, second recovers.", "max_repairs": 0, "allow_fallback": False}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        r1 = await client.post("/v1/extract", json=payload)
        r2 = await client.post("/v1/extract", json=payload)

    assert r1.json()["status"] == "DEGRADED" and r1.json()["extraction"] is None
    assert r2.json()["status"] == "VALID" and r2.json()["cached"] is False
    assert len(backend.calls) == 2


@pytest.mark.asyncio
async def test_targeted_field_path_repair_succeeds():
    bad_enum = GOOD_JSON.replace('"retrieval"', '"not_a_valid_task"')
    backend = MockFaultBackend([bad_enum, GOOD_JSON])
    req = ExtractRequest(title="Repair Test", abstract="Needs enum fix.", max_repairs=2)

    resp = await run_repair_loop(req, backend)

    assert resp.status == "VALID"
    assert resp.repaired is True
    assert resp.attempts == 2
    assert resp.extraction == GOOD_OBJ
    # Second prompt must feed back exact Pydantic field path error
    repair_prompt = backend.calls[1][-1]["content"]
    assert "task_type" in repair_prompt and "literal_error" in repair_prompt


@pytest.mark.asyncio
async def test_duplicate_top_level_keys_and_unclosed_tag_repaired():
    dup_json = (
        '{"task_type":"agent","task_type":"retrieval","modalities":["text"],'
        '"benchmarks":[],"open_source":true,"claims_sota":false,'
        '"method_keywords":["a","b","c"],"one_line_summary":"s","limitation_mentioned":null}'
    )
    be_dup = MockFaultBackend([dup_json, GOOD_JSON])
    r_dup = await run_repair_loop(ExtractRequest(title="Dup", abstract="A", max_repairs=1), be_dup)
    assert r_dup.status == "VALID" and r_dup.repaired is True
    assert "duplicate_top_level_keys" in be_dup.calls[1][-1]["content"]

    be_tag = MockFaultBackend([f"<answer>{GOOD_JSON}", GOOD_JSON])
    r_tag = await run_repair_loop(ExtractRequest(title="Tag", abstract="B", max_repairs=1), be_tag)
    assert r_tag.status == "VALID" and r_tag.repaired is True
    assert "unclosed_answer_tag" in be_tag.calls[1][-1]["content"]

    # Reversed tags and trailing unclosed tag must be caught cleanly (no IndexError, no false rescue)
    be_rev = MockFaultBackend([f"</answer><answer>{GOOD_JSON}", f"<answer>{GOOD_JSON}</answer><answer>{{unclosed", GOOD_JSON])
    r_rev = await run_repair_loop(ExtractRequest(title="RevTag", abstract="C", max_repairs=2), be_rev)
    assert r_rev.status == "VALID" and r_rev.repaired is True and r_rev.attempts == 3
    assert "unclosed_answer_tag" in be_rev.calls[1][-1]["content"]
    assert "unclosed_answer_tag" in be_rev.calls[2][-1]["content"]


@pytest.mark.asyncio
async def test_fallback_and_full_degraded():
    primary = MockFaultBackend(["{broken", "{still broken"])
    fallback = MockFaultBackend([GOOD_JSON])
    req = ExtractRequest(title="FB", abstract="Needs fallback.", max_repairs=1, allow_fallback=True)
    resp = await run_repair_loop(req, primary, fallback_backend=fallback)
    assert resp.status == "VALID" and resp.fallback_used is True and resp.attempts == 3
    assert any(e["stage"] == "fallback" for e in resp.trace)

    # Both primary and fallback fail -> explicit DEGRADED
    p2 = MockFaultBackend([RuntimeError("primary down"), RuntimeError("primary down")])
    f2 = MockFaultBackend([RuntimeError("fallback down")])
    resp2 = await run_repair_loop(req, p2, fallback_backend=f2)
    assert resp2.status == "DEGRADED" and resp2.extraction is None and resp2.fallback_used is True
    assert len(resp2.errors) >= 1 and "fallback_error" in resp2.errors[0]


@pytest.mark.asyncio
async def test_multiturn_bm25_excludes_self_and_emits_retrieve():
    from src.data.to_sft_format import STUDENT_SYSTEM
    from src.training.grpo_train_mt import MT_PROTOCOL_SUFFIX

    idx = BM25Index.build([
        {"id": "p_self", "title": "Self Paper GRPO", "abstract": "Target paper about GRPO retrieval."},
        {"id": "p_other", "title": "Related GRPO Retrieval", "abstract": "Neighbor abstract with MS MARCO results."},
    ])
    # Genuine multi-turn: model emits <search>, receives <information>, then emits <answer>
    backend = MockFaultBackend([
        "Thinking {draft <search>GRPO retrieval MS MARCO</search>",
        f"<answer>{GOOD_JSON}</answer>",
    ])
    req = ExtractRequest(paper_id="p_self", title="Self Paper GRPO", abstract="GRPO retrieval", mode="multiturn", max_turns=3)
    resp = await run_repair_loop(req, backend, index=idx)

    assert resp.status == "VALID" and resp.repaired is False and resp.attempts == 2
    assert backend.calls[0][0]["content"] == STUDENT_SYSTEM + MT_PROTOCOL_SUFFIX
    assert "<information>" not in backend.calls[0][1]["content"]
    ret_events = [e for e in resp.trace if e["stage"] == "retrieve"]
    assert len(ret_events) == 1
    assert "p_self" not in ret_events[0]["hit_ids"]
    assert "p_other" in ret_events[0]["hit_ids"]
    assert "<information>" in backend.calls[1][-1]["content"]

    # Direct answer in multiturn must NOT trigger unnecessary retrieval
    direct_be = MockFaultBackend([f"<answer>{GOOD_JSON}</answer>"])
    direct_resp = await run_repair_loop(req, direct_be, index=idx)
    assert direct_resp.status == "VALID" and not any(e["stage"] == "retrieve" for e in direct_resp.trace)

    # Budget exhaustion: searching on every turn ends in explicit DEGRADED
    loop_be = MockFaultBackend(["<search>GRPO</search>", "<search>MS MARCO</search>"])
    ex_resp = await run_repair_loop(
        ExtractRequest(paper_id="p_self", title="Self", abstract="Abs", mode="multiturn", max_turns=2, allow_fallback=False),
        loop_be,
        index=idx,
    )
    assert ex_resp.status == "DEGRADED" and "max_turns_exceeded" in ex_resp.errors


@pytest.mark.asyncio
async def test_sse_stream_headers_and_event_sequence():
    backend = MockFaultBackend(["{bad", GOOD_JSON])
    api = create_app(backend=backend)
    payload = {"title": "Stream Paper", "abstract": "Tests SSE event progression.", "max_repairs": 1}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        async with client.stream("POST", "/v1/extract/stream", json=payload) as sr1:
            body1 = (await sr1.aread()).decode("utf-8")
            hdrs = {k.lower(): v for k, v in sr1.headers.items()}
        async with client.stream("POST", "/v1/extract/stream", json=payload) as sr2:
            body2 = (await sr2.aread()).decode("utf-8")

    assert "text/event-stream" in hdrs["content-type"]
    assert hdrs["cache-control"] == "no-cache"
    assert hdrs["x-accel-buffering"] == "no"

    evs1 = [ln[7:].strip() for ln in body1.splitlines() if ln.startswith("event: ")]
    assert evs1 == ["draft", "validate", "repair", "validate", "done"]
    evs2 = [ln[7:].strip() for ln in body2.splitlines() if ln.startswith("event: ")]
    assert evs2 == ["cache_hit", "done"]


@pytest.mark.asyncio
async def test_cancel_event_aborts_inflight_generation():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_gen(_msgs):
        started.set()
        try:
            await asyncio.sleep(5.0)
            return GOOD_JSON
        except asyncio.CancelledError:
            cancelled.set()
            raise

    cancel = asyncio.Event()
    backend = MockFaultBackend([slow_gen])
    req = ExtractRequest(title="Cancel Paper", abstract="Long running step.")
    task = asyncio.create_task(run_repair_loop(req, backend, step_timeout_s=5.0, cancel_event=cancel))

    await asyncio.wait_for(started.wait(), timeout=1.0)
    cancel.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1.0)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_sse_stream_disconnect_cancels_and_releases_semaphore():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_then_fast(_msgs):
        if not started.is_set():
            started.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return GOOD_JSON

    api = create_app(backend=MockFaultBackend([slow_then_fast, GOOD_JSON]), max_concurrency=1, step_timeout_s=5.0)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        stream_task = asyncio.create_task(
            client.post("/v1/extract/stream", json={"title": "Slow SSE", "abstract": "Client drops."})
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        stream_task.cancel()
        await asyncio.gather(stream_task, return_exceptions=True)
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)
        # Semaphore must be released so next request succeeds immediately
        r_next = await client.post("/v1/extract", json={"title": "Next Paper", "abstract": "Should not block."})
    assert r_next.status_code == 200 and r_next.json()["status"] == "VALID"


@pytest.mark.asyncio
async def test_rate_limit_429_and_mock_redis_lua_contract():
    # 1. HTTP 429 + Retry-After anti-spoofing: varying x-client-id from same peer IP must NOT bypass limit
    api = create_app(backend=MockFaultBackend([GOOD_JSON, GOOD_JSON]), rate_capacity=1.0, rate_refill_per_s=0.05)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        r1 = await client.post("/v1/extract", json={"title": "R1", "abstract": "A1"}, headers={"x-client-id": "spoof-1"})
        r2 = await client.post("/v1/extract", json={"title": "R2", "abstract": "A2"}, headers={"x-client-id": "spoof-2"})
    assert r1.status_code == 200
    assert r2.status_code == 429
    assert int(r2.headers["retry-after"]) >= 1

    # Validated trusted API keys get isolated buckets; invalid keys fall back to peer IP
    key_api = create_app(
        backend=MockFaultBackend([GOOD_JSON, GOOD_JSON, GOOD_JSON]),
        rate_capacity=1.0,
        rate_refill_per_s=0.05,
        trusted_api_keys={"k-alpha", "k-beta"},
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=key_api), base_url="http://test") as client:
        ka = await client.post("/v1/extract", json={"title": "K1", "abstract": "A1"}, headers={"x-api-key": "k-alpha"})
        kb = await client.post("/v1/extract", json={"title": "K2", "abstract": "A2"}, headers={"authorization": "Bearer k-beta"})
        ku1 = await client.post("/v1/extract", json={"title": "U1", "abstract": "A3"}, headers={"x-api-key": "bad-key"})
        ku2 = await client.post("/v1/extract", json={"title": "U2", "abstract": "A4"}, headers={"x-client-id": "spoof"})
    assert ka.status_code == 200 and kb.status_code == 200 and ku1.status_code == 200 and ku2.status_code == 429

    # 2. Mock Redis verifying Lua script contract & DEGRADED guard
    class FakeRedis:
        def __init__(self):
            self.kv: dict[str, str] = {}
            self.eval_calls: list[tuple] = []
            self.set_calls: list[tuple] = []

        async def get(self, k):
            return self.kv.get(k)

        async def set(self, k, v, nx=False, ex=None):
            self.set_calls.append((k, v, nx, ex))
            if nx and k in self.kv:
                return False
            self.kv[k] = v
            return True

        async def eval(self, script, numkeys, *args):
            self.eval_calls.append((script, numkeys, args))
            if script == TOKEN_BUCKET_LUA:
                return [1, 0] if len(self.eval_calls) == 1 else [0, 1500]
            if script == RELEASE_LOCK_LUA:
                k, tok = args[0], args[1]
                if self.kv.get(k) == tok:
                    del self.kv[k]
                    return 1
                return 0
            if script == RENEW_LOCK_LUA:
                k, tok = args[0], args[1]
                return 1 if self.kv.get(k) == tok else 0
            if script == SET_CACHE_IF_OWNER_LUA:
                lk, ck, tok, val = args[0], args[1], args[2], args[3]
                if self.kv.get(lk) == tok:
                    self.kv[ck] = val
                    return 1
                return 0
            raise AssertionError("unexpected lua script")

        async def ping(self):
            return True

    fake = FakeRedis()
    store = RedisStore(fake)
    assert store.mode == "redis" and await store.ping() is True
    assert await store.allow_request("u1", 2.0, 1.0) == (True, 0.0)
    assert await store.allow_request("u1", 2.0, 1.0) == (False, 1.5)
    assert fake.eval_calls[0][0] == TOKEN_BUCKET_LUA
    assert await store.acquire_lock("k1", "tok1", 30) is True
    assert await store.acquire_lock("k1", "tok2", 30) is False
    await store.release_lock("k1", "tok1")
    assert any(c[0] == RELEASE_LOCK_LUA for c in fake.eval_calls)
    await store.set_cache("k_deg", {"status": "DEGRADED"})
    assert await store.get_cache("k_deg") is None
    await store.set_cache("k_ok", {"status": "VALID", "x": 1})
    assert (await store.get_cache("k_ok"))["x"] == 1


@pytest.mark.asyncio
async def test_concurrency_semaphore_and_stampede_coalescing():
    # 1. Semaphore limits max concurrent backend calls to 2
    active = 0
    peak = 0

    async def tracked_gen(_msgs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return GOOD_JSON

    api_sem = create_app(backend=MockFaultBackend([tracked_gen] * 6), max_concurrency=2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_sem), base_url="http://test") as client:
        resps = await asyncio.gather(*(
            client.post("/v1/extract", json={"title": f"Distinct {i}", "abstract": f"Abs {i}"})
            for i in range(6)
        ))
    assert all(r.status_code == 200 and r.json()["status"] == "VALID" for r in resps)
    assert peak <= 2

    # 2. Anti-stampede: 5 concurrent identical requests only invoke backend once
    calls = 0

    async def slow_once(_msgs):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.08)
        return GOOD_JSON

    api_lock = create_app(backend=MockFaultBackend([slow_once] * 5))
    same = {"title": "Hot Paper", "abstract": "Burst identical requests."}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api_lock), base_url="http://test") as client:
        burst = await asyncio.gather(*(client.post("/v1/extract", json=same) for _ in range(5)))
    bodies = [r.json() for r in burst]
    assert calls == 1
    assert sum(1 for b in bodies if not b["cached"]) == 1
    assert sum(1 for b in bodies if b["cached"]) == 4


@pytest.mark.asyncio
async def test_trace_credential_redaction():
    dirty = {
        "api_key": "sk-secret12345678",
        "Authorization": "Bearer topsecret.jwt.token",
        "nested": [
            {"password": "pw", "msg": "failed with Bearer abc.def.ghi and sk-live1234567890"},
            "token=xyz999",
        ],
    }
    clean = redact_trace(dirty)
    blob = json.dumps(clean)
    assert "sk-secret12345678" not in blob
    assert "topsecret.jwt.token" not in blob
    assert "abc.def.ghi" not in blob
    assert "sk-live1234567890" not in blob
    assert "xyz999" not in blob
    assert clean["api_key"] == "[REDACTED]" and clean["Authorization"] == "[REDACTED]"

    # Also verify runtime error containing Bearer token is redacted in trace
    be = MockFaultBackend([RuntimeError("401 Authorization: Bearer supersecret_token_999")])
    resp = await run_repair_loop(ExtractRequest(title="Red", abstract="A", max_repairs=0, allow_fallback=False), be)
    assert "supersecret_token_999" not in json.dumps(resp.trace)


@pytest.mark.asyncio
async def test_openai_compat_backend_and_regression_gate():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": GOOD_JSON}}]})

    client = httpx.AsyncClient(base_url="http://mock-vllm/v1", transport=httpx.MockTransport(handler))
    be = OpenAICompatBackend("http://mock-vllm/v1", "qwen3-4b-r1", api_key="k-test", max_tokens=768, client=client)
    resp_single = await run_repair_loop(ExtractRequest(title="S", abstract="A", mode="single"), be, max_tokens=512)
    assert resp_single.status == "VALID"
    assert seen["auth"] == "Bearer k-test" and seen["path"] == "/v1/chat/completions"
    assert seen["body"]["max_tokens"] == 512 and seen["body"]["response_format"] == {"type": "json_object"}
    resp_mt = await run_repair_loop(ExtractRequest(title="M", abstract="A", mode="multiturn"), be, max_tokens=640)
    assert resp_mt.status == "VALID"
    assert seen["body"]["max_tokens"] == 640 and "response_format" not in seen["body"]
    await be.aclose()

    report = await run_regression_gate()
    assert report["harness_mode"] == "offline_synthetic_fault_contract"
    assert report["passed"] is True
    assert all(report["gates"].values())
    assert report["samples"] >= 20
    assert report["overall_f1"] >= 0.90
    assert report["avg_post_reward"] > report["avg_first_reward"]


@pytest.mark.asyncio
async def test_health_ping_timeout_returns_503():
    class _HangingStore(InMemoryStore):
        mode = "redis"

        async def ping(self) -> bool:
            await asyncio.sleep(5.0)
            return True

    api = create_app(backend=MockFaultBackend([GOOD_JSON]), store=_HangingStore(), model_id="timeout-probe-model")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        r = await asyncio.wait_for(client.get("/health"), timeout=2.5)
    assert r.status_code == 503
    body = r.json()
    assert body["status"] == "degraded" and body["redis_ok"] is False and body["model_id"] == "timeout-probe-model"


@pytest.mark.asyncio
async def test_expired_owner_cannot_commit(monkeypatch):
    import importlib
    from types import SimpleNamespace

    mod = importlib.import_module("src.serving.cache_ratelimit")
    now = [0.0]
    monkeypatch.setattr(mod, "time", SimpleNamespace(monotonic=lambda: now[0]))

    started = asyncio.Event()
    finish = asyncio.Event()

    async def old(_):
        started.set()
        await finish.wait()
        return GOOD_JSON

    new = dict(GOOD_OBJ, task_type="agent")
    backend = MockFaultBackend([old, json.dumps(new)])
    api = create_app(backend=backend, store=InMemoryStore(), max_concurrency=2)
    payload = {"title": "T", "abstract": "A"}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        a = asyncio.create_task(client.post("/v1/extract", json=payload))
        try:
            await asyncio.wait_for(started.wait(), 1)
            now[0] = 31.0
            b = await asyncio.wait_for(client.post("/v1/extract", json=payload), 1)
            assert b.json()["extraction"] == new
        finally:
            finish.set()
            await asyncio.gather(a, return_exceptions=True)

        result = (await client.post("/v1/extract", json=payload)).json()
        assert result["cached"]
        assert result["extraction"] == new


@pytest.mark.asyncio
async def test_stream_send_failure_cleans_up():
    from starlette.requests import ClientDisconnect, Request

    started = asyncio.Event()
    stop = asyncio.Event()
    exited = asyncio.Event()

    async def slow(_):
        started.set()
        try:
            await stop.wait()
            return GOOD_JSON
        finally:
            exited.set()

    store = InMemoryStore()
    api = create_app(backend=MockFaultBackend(["bad", slow]), store=store, max_concurrency=1)
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}, "headers": []}

    async def receive():
        await stop.wait()
        return {"type": "http.disconnect"}

    async def send(msg):
        if msg.get("body"):
            await asyncio.wait_for(started.wait(), 1)
            raise OSError("disconnected")

    endpoint = next(r.endpoint for r in api.routes if r.path == "/v1/extract/stream")
    response = await endpoint(ExtractRequest(title="T", abstract="A"), Request(scope, receive))

    try:
        try:
            await asyncio.wait_for(response(scope, receive, send), 1)
        except (ClientDisconnect, OSError):
            pass
        assert started.is_set()
        await asyncio.wait_for(exited.wait(), 0.5)
        assert not store._locks
    finally:
        stop.set()
        iterator = response.body_iterator
        if hasattr(iterator, "aclose"):
            await iterator.aclose()


@pytest.mark.asyncio
async def test_stream_failure_has_safe_terminal():
    marker = "SYNTHETIC_ONLY"

    class BadStore(InMemoryStore):
        async def set_cache(self, *args, **kwargs):
            raise RuntimeError(marker)

    backend = MockFaultBackend([
        RuntimeError(marker),
        RuntimeError(marker),
        RuntimeError(marker),
        GOOD_JSON,
    ])
    api = create_app(backend=backend, store=BadStore())
    payload = {"title": "T", "abstract": "A", "max_repairs": 1}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        normal = await client.post("/v1/extract", json=payload)
        stream = await client.post("/v1/extract/stream", json=payload)

    events = [line[7:].strip() for line in stream.text.splitlines() if line.startswith("event: ")]
    assert normal.json()["status"] == "DEGRADED"
    assert marker not in normal.text
    assert marker not in stream.text
    assert marker not in repr(backend.calls)
    assert events
    assert events[-1] in ("done", "error")
    assert (events.count("done") + events.count("error")) == 1


@pytest.mark.asyncio
async def test_cache_key_no_pipe_collision_and_bare_json_with_literal_answer_tag():
    assert make_cache_key("m", "single", "A|B", "C") != make_cache_key("m", "single", "A", "B|C")
    literal_obj = dict(GOOD_OBJ, one_line_summary="Explains <answer> and </answer> formatting.")
    r1 = await run_repair_loop(
        ExtractRequest(title="Lit", abstract="Abs", max_repairs=0, allow_fallback=False),
        MockFaultBackend([json.dumps(literal_obj)]),
    )
    assert r1.status == "VALID" and r1.extraction == literal_obj

    r2 = await run_repair_loop(
        ExtractRequest(title="LitWrap", abstract="Abs", max_repairs=0, allow_fallback=False),
        MockFaultBackend([f"<answer>{json.dumps(literal_obj)}</answer>"]),
    )
    assert r2.status == "VALID" and r2.extraction == literal_obj

    for bad in (f"{GOOD_JSON}</answer>", f"<answer><answer>{GOOD_JSON}</answer>", f"<search>{GOOD_JSON}</search>", f"[{GOOD_JSON}]"):
        rb = await run_repair_loop(
            ExtractRequest(title="BadTag", abstract="Abs", max_repairs=0, allow_fallback=False),
            MockFaultBackend([bad]),
        )
        assert rb.status == "DEGRADED"


@pytest.mark.asyncio
async def test_regression_gate_idempotent_twice():
    r1 = await run_regression_gate()
    r2 = await run_regression_gate()
    assert r1["passed"] is True and r2["passed"] is True


@pytest.mark.asyncio
async def test_health_live_model_id_503_and_lifespan_cleanup():
    closed: list[str] = []

    class ClosableBackend:
        def __init__(self, tag: str, model: str):
            self.tag = tag
            self.model = model

        async def generate(self, messages, *, timeout_s: float) -> str:
            return GOOD_JSON

        async def aclose(self) -> None:
            closed.append(self.tag)

    class DownStore(InMemoryStore):
        mode = "redis"

        async def ping(self) -> bool:
            raise ConnectionError("redis unreachable")

        async def aclose(self) -> None:
            closed.append("store")

    primary = ClosableBackend("primary", "runtime-v2-model")
    fallback = ClosableBackend("fallback", "fallback-model")
    api = create_app(backend=primary, fallback_backend=fallback, store=DownStore(), model_id="stale-default")
    async with api.router.lifespan_context(api):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
            h = await client.get("/health")
            assert h.status_code == 503
            hj = h.json()
            assert hj["status"] == "degraded" and hj["redis_ok"] is False and hj["model_id"] == "runtime-v2-model"
    assert set(closed) == {"primary", "fallback", "store"}


@pytest.mark.asyncio
async def test_cache_hits_do_not_pollute_metrics_or_latency():
    backend = MockFaultBackend(["{broken", (0.03, GOOD_JSON)])
    store = InMemoryStore()
    api = create_app(backend=backend, store=store)
    payload = {"title": "Metric Isolation", "abstract": "Repaired then cached.", "max_repairs": 1}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        r1 = await client.post("/v1/extract", json=payload)
        for _ in range(4):
            rh = await client.post("/v1/extract", json=payload)
            assert rh.json()["cached"] is True
        m = (await client.get("/metrics")).json()

    assert r1.json()["repaired"] is True
    assert m["total_requests"] == 5 and m["cache_hits"] == 4 and m["compute_requests"] == 1
    assert m["first_pass_valid_rate"] == 0.0 and m["post_repair_valid_rate"] == 1.0
    assert m["p50_ms"] >= 20.0

    # Defensive read guard: stale DEGRADED payload in cache must be ignored
    ck = make_cache_key("qwen3-4b-r1", "single", "Corrupt", "A", max_repairs=2, allow_fallback=True, retrieval_index_version="none")
    store._cache[ck] = (9e12, {"status": "DEGRADED", "extraction": None})
    api2 = create_app(backend=MockFaultBackend([GOOD_JSON]), store=store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api2), base_url="http://test") as client:
        rc = await client.post("/v1/extract", json={"title": "Corrupt", "abstract": "A"})
    assert rc.json()["status"] == "VALID" and rc.json()["cached"] is False


@pytest.mark.asyncio
async def test_unclosed_brace_never_swallows_tags_and_bounded_locks():
    # Unclosed '{' before <answer> must still extract <answer> cleanly
    be = MockFaultBackend([f"Reasoning {{oops unmatched\n<answer>{GOOD_JSON}</answer>"])
    resp = await run_repair_loop(ExtractRequest(title="Brace", abstract="A", max_repairs=0, allow_fallback=False), be)
    assert resp.status == "VALID" and resp.extraction == GOOD_OBJ

    # Unclosed '{' with unmatched quote before <answer>
    be_q = MockFaultBackend([f'Note {{"oops <answer>{GOOD_JSON}</answer>'])
    resp_q = await run_repair_loop(ExtractRequest(title="BraceQ", abstract="A", max_repairs=0, allow_fallback=False), be_q)
    assert resp_q.status == "VALID" and resp_q.extraction == GOOD_OBJ

    # Bounded InMemoryStore._locks evicts expired entries and caps active locks
    store = InMemoryStore(max_entries=4, max_locks=4)
    for i in range(4):
        assert await store.acquire_lock(f"k{i}", f"t{i}", ttl_s=10) is True
    assert await store.acquire_lock("k-overflow", "t-ovf", ttl_s=10) is False
    assert len(store._locks) == 4
    for i in range(4):
        store._locks[f"k{i}"] = (f"t{i}", 0.0)
    assert await store.acquire_lock("k-after-expiry", "t-new", ttl_s=10) is True
    assert len(store._locks) == 1

    # Cache key v2 isolates retrieval_index_version
    assert make_cache_key("m", "multiturn", "T", "A", retrieval_index_version="v1") != make_cache_key(
        "m", "multiturn", "T", "A", retrieval_index_version="v2"
    )
