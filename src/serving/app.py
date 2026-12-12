"""FastAPI online extraction service with sync/SSE endpoints, concurrency guard, and metrics."""
from __future__ import annotations
import asyncio, json, math, os, time, uuid
from collections import deque
from typing import Any, Awaitable, Callable
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from src.retrieval.bm25_index import BM25Index
from src.serving.cache_ratelimit import CACHEABLE_STATUSES, InMemoryStore, RedisStore, build_store, make_cache_key
from src.serving.repair_loop import ExtractRequest, ExtractResponse, ExtractorBackend, OpenAICompatBackend, run_repair_loop

_pct = lambda vals, q: round(sorted(vals)[min(len(vals) - 1, max(0, math.ceil(len(vals) * q) - 1))], 2) if vals else 0.0


class _ManagedStreamingResponse(StreamingResponse):
    def __init__(self, content: Any, cleanup: Callable[[], Awaitable[None]], **kwargs: Any):
        super().__init__(content, **kwargs)
        self._cleanup = cleanup

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._cleanup()


def create_app(
    *, backend: ExtractorBackend | None = None, fallback_backend: ExtractorBackend | None = None, index: BM25Index | None = None,
    store: InMemoryStore | RedisStore | None = None, model_id: str = "qwen3-4b-r1", max_concurrency: int = 8,
    rate_capacity: float = 20.0, rate_refill_per_s: float = 5.0, step_timeout_s: float = 10.0, cache_ttl_s: int = 3600,
) -> FastAPI:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")
    api, active_store, sem = FastAPI(title="AcademicExtract-R1 Serving"), store or build_store(), asyncio.Semaphore(max_concurrency)
    active_backend = backend or OpenAICompatBackend(os.environ.get("SERVING_BASE_URL", "http://127.0.0.1:8001/v1"), os.environ.get("SERVING_MODEL", model_id), os.environ.get("SERVING_API_KEY", ""), step_timeout_s)
    effective_model_id = str(getattr(active_backend, "model", None) or model_id)
    st: dict[str, Any] = {"total": 0, "hits": 0, "first": 0, "post": 0, "fb": 0, "deg": 0, "lat": deque(maxlen=1000)}
    def record(r: ExtractResponse) -> ExtractResponse:
        st["total"] += 1; st["hits"] += int(r.cached); st["post"] += int(r.status in CACHEABLE_STATUSES); st["fb"] += int(r.fallback_used)
        st["first"] += int(r.status in CACHEABLE_STATUSES and not r.repaired and not r.fallback_used); st["deg"] += int(r.status == "DEGRADED"); st["lat"].append(r.latency_ms); return r
    async def limit_err(request: Request) -> JSONResponse | None:
        ck = request.headers.get("x-client-id") or (request.client.host if request.client else "anon")
        ok, retry = await active_store.allow_request(ck, rate_capacity, rate_refill_per_s)
        return None if ok else JSONResponse({"detail": "rate limit exceeded"}, status_code=429, headers={"Retry-After": str(max(1, math.ceil(retry)))})
    async def execute(req: ExtractRequest, on_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None, cancel: asyncio.Event | None = None) -> ExtractResponse:
        t0 = time.perf_counter()
        ckey = make_cache_key(
            effective_model_id, req.mode, req.title, req.abstract,
            paper_id=req.paper_id, max_repairs=req.max_repairs, allow_fallback=req.allow_fallback,
        )
        rid, lock_tok = uuid.uuid4().hex[:12], None
        async def hit(obj: dict[str, Any]) -> ExtractResponse:
            resp = ExtractResponse(**{**obj, "request_id": rid, "cached": True, "latency_ms": 0.0})
            if on_event: await on_event("cache_hit", {"request_id": rid, "cached": True, "status": resp.status})
            return record(resp)
        if not req.bypass_cache:
            tok = uuid.uuid4().hex
            for _ in range(200):
                if c := await active_store.get_cache(ckey): return await hit(c)
                if await active_store.acquire_lock(ckey, tok, 30): lock_tok = tok; break
                if cancel and cancel.is_set(): raise asyncio.CancelledError("cancelled")
                await asyncio.sleep(0.02)
            if lock_tok is None:
                if c := await active_store.get_cache(ckey): return await hit(c)
                return record(ExtractResponse(
                    request_id=rid, status="DEGRADED", extraction=None,
                    errors=["cache_lock_timeout"], attempts=0,
                    latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                ))
        try:
            if not req.bypass_cache and (c := await active_store.get_cache(ckey)): return await hit(c)
            async with sem:
                if not req.bypass_cache and (c := await active_store.get_cache(ckey)): return await hit(c)
                if lock_tok is not None:
                    still_owner = await active_store.renew_lock(ckey, lock_tok, 30)
                    if not still_owner:
                        if not req.bypass_cache and (c := await active_store.get_cache(ckey)): return await hit(c)
                        new_tok = uuid.uuid4().hex
                        if await active_store.acquire_lock(ckey, new_tok, 30):
                            lock_tok = new_tok
                        else:
                            lock_tok = None
                            return record(ExtractResponse(
                                request_id=rid, status="DEGRADED", extraction=None,
                                errors=["cache_lock_timeout"], attempts=0,
                                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                            ))
                stop_hb = asyncio.Event()
                hb_task: asyncio.Task[Any] | None = None
                if lock_tok is not None:
                    cur_tok = lock_tok
                    async def _heartbeat() -> None:
                        try:
                            while not stop_hb.is_set():
                                try:
                                    await asyncio.wait_for(stop_hb.wait(), timeout=10.0)
                                    break
                                except asyncio.TimeoutError:
                                    if not await active_store.renew_lock(ckey, cur_tok, 30):
                                        break
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            pass
                    hb_task = asyncio.create_task(_heartbeat())
                try:
                    resp = await run_repair_loop(req, active_backend, fallback_backend=fallback_backend, index=index, step_timeout_s=step_timeout_s, cancel_event=cancel, on_event=on_event, request_id=rid)
                finally:
                    stop_hb.set()
                    if hb_task is not None:
                        hb_task.cancel()
                        await asyncio.gather(hb_task, return_exceptions=True)
            retrieve_failed = any(ev.get("stage") == "retrieve" and ev.get("status") == "error" for ev in resp.trace)
            if not req.bypass_cache and not retrieve_failed and resp.status in CACHEABLE_STATUSES:
                try:
                    if lock_tok is not None:
                        await active_store.set_cache_if_owner(ckey, resp.model_dump(), lock_tok, cache_ttl_s)
                    else:
                        await active_store.set_cache(ckey, resp.model_dump(), cache_ttl_s)
                except Exception:
                    pass
            return record(resp)
        finally:
            if lock_tok:
                try:
                    await active_store.release_lock(ckey, lock_tok)
                except Exception:
                    pass
    @api.post("/v1/extract", response_model=ExtractResponse)
    async def extract(req: ExtractRequest, request: Request): return denied if (denied := await limit_err(request)) else await execute(req)
    @api.post("/v1/extract/stream")
    async def extract_stream(req: ExtractRequest, request: Request):
        if denied := await limit_err(request): return denied
        q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue(); cancel = asyncio.Event()
        task_holder: list[asyncio.Task[Any]] = []
        async def push(stage: str, data: dict[str, Any]) -> None:
            if await request.is_disconnected(): cancel.set(); raise asyncio.CancelledError("disconnected")
            await q.put((stage, data))
        async def worker() -> None:
            try:
                await q.put(("done", (await execute(req, on_event=push, cancel=cancel)).model_dump()))
            except asyncio.CancelledError:
                pass
            except Exception:
                if not cancel.is_set():
                    await q.put(("error", {"request_id": uuid.uuid4().hex[:12], "detail": "internal_stream_error"}))
            finally:
                await q.put(None)
        async def gen():
            task = asyncio.create_task(worker())
            task_holder.append(task)
            try:
                while True:
                    if await request.is_disconnected(): cancel.set(); break
                    try: item = await asyncio.wait_for(q.get(), timeout=0.05)
                    except asyncio.TimeoutError: continue
                    if item is None: break
                    yield f"event: {item[0]}\ndata: {json.dumps(item[1], ensure_ascii=False)}\n\n"
            finally: cancel.set(); task.cancel(); await asyncio.gather(task, return_exceptions=True)
        body_iter = gen()
        async def _cleanup() -> None:
            cancel.set()
            if task_holder:
                t = task_holder[0]
                if not t.done():
                    t.cancel()
                await asyncio.gather(t, return_exceptions=True)
            if hasattr(body_iter, "aclose"):
                try:
                    await body_iter.aclose()
                except Exception:
                    pass
        return _ManagedStreamingResponse(body_iter, cleanup=_cleanup, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
    @api.get("/health")
    async def health(): return {"status": "ok", "mode": active_store.mode, "redis_ok": await active_store.ping(), "model_id": model_id}
    @api.get("/metrics")
    async def metrics():
        n, lats = max(1, st["total"]), list(st["lat"])
        return {"mode": active_store.mode, "total_requests": st["total"], "cache_hit_rate": round(st["hits"] / n, 4), "first_pass_valid_rate": round(st["first"] / n, 4),
                "post_repair_valid_rate": round(st["post"] / n, 4), "fallback_rate": round(st["fb"] / n, 4), "degraded_rate": round(st["deg"] / n, 4), "p50_ms": _pct(lats, 0.50), "p95_ms": _pct(lats, 0.95)}
    return api

app = create_app()
