"""Online Pydantic Schema Repair Loop with timeout, cancellation, fallback, and trace redaction."""
from __future__ import annotations
import asyncio, inspect, json, re, time, uuid
from typing import Any, Awaitable, Callable, Literal, Protocol
import httpx
from pydantic import BaseModel, ConfigDict, Field
from src.retrieval.bm25_index import BM25Index, format_passages
from src.reward.reward_v1 import extract_json_str, has_duplicate_top_level_keys
from src.schema_model import INVALID, SOFT_VIOLATION, VALID, validate_extraction

_SECRET_KEY_RE = re.compile(r"(api[_-]?key|token|secret|password|authorization)", re.I)
_SECRET_VAL_RE = re.compile(r"(?i)(Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+)")
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_SYS_PROMPT = "Extract paper metadata as strict JSON: task_type, modalities, benchmarks, open_source, claims_sota, method_keywords, one_line_summary, limitation_mentioned."
MAX_RAW_CHARS = 65536

class ExtractRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    paper_id: str | None = None; title: str = Field(..., min_length=1, max_length=512); abstract: str = Field(..., min_length=1, max_length=8000)
    mode: Literal["single", "multiturn"] = "single"; max_repairs: int = Field(default=2, ge=0, le=3); allow_fallback: bool = True; bypass_cache: bool = False
class ExtractResponse(BaseModel):
    request_id: str; status: Literal["VALID", "SOFT_VIOLATION", "DEGRADED"]; extraction: dict[str, Any] | None = None
    errors: list[str] = []; soft_flags: list[str] = []; cached: bool = False; attempts: int = 0
    repaired: bool = False; fallback_used: bool = False; latency_ms: float = 0.0; trace: list[dict[str, Any]] = []

class ExtractorBackend(Protocol):
    async def generate(self, messages: list[dict[str, str]], *, timeout_s: float) -> str: ...

class OpenAICompatBackend:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_s: float = 15.0, client: httpx.AsyncClient | None = None):
        self.model, self.api_key, self._client = model, api_key, client or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s)
    async def generate(self, messages: list[dict[str, str]], *, timeout_s: float) -> str:
        r = await self._client.post("/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}, timeout=timeout_s, json={"model": self.model, "messages": messages, "temperature": 0.0})
        r.raise_for_status(); return str(r.json()["choices"][0]["message"]["content"])
    async def aclose(self) -> None: await self._client.aclose()
class MockFaultBackend:
    def __init__(self, responses: list[Any], default: str = ""): self._queue, self._default, self.calls = list(responses), default, []
    async def generate(self, messages: list[dict[str, str]], *, timeout_s: float) -> str:
        self.calls.append(messages); item = self._queue.pop(0) if self._queue else self._default
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], (int, float)): await asyncio.sleep(item[0]); item = item[1]
        if isinstance(item, BaseException): raise item
        out = item(messages) if callable(item) else item
        return str(await out if inspect.isawaitable(out) else out)

def redact_trace(obj: Any) -> Any:
    if isinstance(obj, dict): return {k: "[REDACTED]" if _SECRET_KEY_RE.search(str(k)) else redact_trace(v) for k, v in obj.items()}
    if isinstance(obj, list): return [redact_trace(x) for x in obj]
    return _SECRET_VAL_RE.sub("[REDACTED]", obj) if isinstance(obj, str) else obj

def _classify_upstream_error(tag: str, exc: Exception) -> str:
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        return f"{tag}_error: timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"{tag}_error: upstream_http_{exc.response.status_code}"
    if isinstance(exc, httpx.HTTPError):
        return f"{tag}_error: upstream_transport_error"
    return f"{tag}_error: upstream_failure"


def _is_single_balanced_json_object(s: str) -> bool:
    if not (s.startswith("{") and s.endswith("}")):
        return False
    depth, in_str, esc = 0, False, False
    for idx, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return idx == len(s) - 1
    return False


def _scan_protocol_tags(s: str) -> tuple[str | None, list[str], bool]:
    """Scan action tags outside JSON string literals. Returns (error_code, answer_bodies, has_other_tags)."""
    in_str, esc, brace_depth = False, False, 0
    ans_start: int | None = None
    answers: list[str] = []
    has_other = False
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if brace_depth > 0:
            if esc:
                esc = False
                i += 1
                continue
            if ch == "\\" and in_str:
                esc = True
                i += 1
                continue
            if ch == '"':
                in_str = not in_str
                i += 1
                continue
            if not in_str:
                if ch == "{":
                    brace_depth += 1
                elif ch == "}":
                    brace_depth -= 1
            i += 1
            continue
        if ch == "{":
            brace_depth = 1
            i += 1
            continue
        if s.startswith("<answer>", i):
            if ans_start is not None:
                return "unclosed_answer_tag", [], has_other
            ans_start = i + len("<answer>")
            i = ans_start
            continue
        if s.startswith("</answer>", i):
            if ans_start is None:
                return "unclosed_answer_tag", [], has_other
            answers.append(s[ans_start:i].strip())
            ans_start = None
            i += len("</answer>")
            continue
        for tag in ("<search>", "</search>", "<information>", "</information>"):
            if s.startswith(tag, i):
                has_other = True
                i += len(tag)
                break
        else:
            i += 1
    if ans_start is not None:
        return "unclosed_answer_tag", [], has_other
    return None, answers, has_other


def _parse_validate(raw: str) -> tuple[str, dict | None, list[str], list[str]]:
    if not isinstance(raw, str):
        return INVALID, None, ["invalid_response_type"], []
    if len(raw) > MAX_RAW_CHARS:
        return INVALID, None, ["response_too_large"], []
    s = raw.strip()
    if not s:
        return INVALID, None, ["no_json_object"], []
    if _is_single_balanced_json_object(s):
        js = s
    else:
        tag_err, answers, has_other = _scan_protocol_tags(s)
        if tag_err:
            return INVALID, None, [tag_err], []
        if answers:
            body = answers[-1]
        elif has_other:
            return INVALID, None, ["no_json_object"], []
        elif s.startswith("["):
            return INVALID, None, ["not a JSON object: list"], []
        else:
            body = s
        if (js := extract_json_str(body)) is None:
            return INVALID, None, ["no_json_object"], []
    try:
        obj = json.loads(js)
    except json.JSONDecodeError as e:
        return INVALID, None, [f"json_decode_error: {e.msg}"], []
    except (ValueError, RecursionError):
        return INVALID, None, ["json_decode_error: value_or_depth_limit"], []
    if has_duplicate_top_level_keys(js):
        return INVALID, None, ["duplicate_top_level_keys"], []
    v = validate_extraction(obj)
    return v["status"], v["parsed"], v["errors"], v["soft_flags"]

async def _await_step(coro: Awaitable[Any], timeout_s: float, cancel: asyncio.Event | None) -> Any:
    if cancel and cancel.is_set():
        if inspect.iscoroutine(coro): coro.close()
        raise asyncio.CancelledError("cancelled")
    task = asyncio.ensure_future(coro)
    if not cancel: return await asyncio.wait_for(task, timeout=timeout_s)
    watch = asyncio.create_task(cancel.wait())
    try:
        done, _ = await asyncio.wait({task, watch}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if task in done: return task.result()
        raise asyncio.CancelledError("cancelled") if watch in done else asyncio.TimeoutError(f"timeout>{timeout_s}s")
    finally:
        for t in (task, watch): t.cancel() if not t.done() else None
        await asyncio.gather(task, watch, return_exceptions=True)
async def run_repair_loop(req: ExtractRequest, backend: ExtractorBackend, *, fallback_backend: ExtractorBackend | None = None, index: BM25Index | None = None, step_timeout_s: float = 10.0, cancel_event: asyncio.Event | None = None, on_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None, request_id: str | None = None) -> ExtractResponse:
    t0, rid, trace, ms = time.perf_counter(), request_id or uuid.uuid4().hex[:12], [], lambda s: round((time.perf_counter() - s) * 1000, 2)
    async def emit(stage: str, **data: Any) -> None:
        if cancel_event and cancel_event.is_set(): raise asyncio.CancelledError("cancelled")
        entry = redact_trace({"stage": stage, **data}); trace.append(entry)
        if on_event: await on_event(stage, entry)
    async def call_val(be: ExtractorBackend, msgs: list[dict[str, str]], stage: str | None, attempt: int, tag: str):
        ts = time.perf_counter()
        try: raw = await _await_step(be.generate(msgs, timeout_s=step_timeout_s), step_timeout_s, cancel_event); st, p, e, f = _parse_validate(raw)
        except Exception as exc: raw, st, p, e, f = "", INVALID, None, [_classify_upstream_error(tag, exc)], []
        if stage: await emit(stage, attempt=attempt, bytes=len(raw.encode()), elapsed_ms=ms(ts), status=st, error_count=len(e))
        await emit("validate", attempt=attempt, elapsed_ms=ms(ts), status=st, errors=e, soft_flags=f, error_count=len(e))
        return raw, st, p, e, f
    user_text = f"Title: {req.title}\nAbstract: {req.abstract}"
    if req.mode == "multiturn" and index is not None:
        ts = time.perf_counter()
        try:
            hits = await _await_step(asyncio.to_thread(index.search, f"{req.title} {req.abstract}", 3, req.paper_id), step_timeout_s, cancel_event)
            user_text += f"\n\n<information>{format_passages(hits)}</information>"
            await emit("retrieve", elapsed_ms=ms(ts), hit_ids=[h["id"] for h in hits], status="ok", error_count=0)
        except Exception as exc:
            err_code = "retrieve_timeout" if isinstance(exc, asyncio.TimeoutError) else "retrieve_failed"
            await emit("retrieve", elapsed_ms=ms(ts), status="error", error_count=1, error=err_code)
    base = [{"role": "system", "content": _SYS_PROMPT}, {"role": "user", "content": user_text}]
    msgs, attempts, last_errs = list(base), 0, []
    for attempt in range(req.max_repairs + 1):
        attempts += 1; raw, st, parsed, errs, flags = await call_val(backend, msgs, "draft" if attempt == 0 else "repair", attempt, "backend")
        if st in (VALID, SOFT_VIOLATION): return ExtractResponse(request_id=rid, status=st, extraction=parsed, soft_flags=flags, attempts=attempts, repaired=attempt > 0, latency_ms=ms(t0), trace=trace)
        last_errs = errs
        if attempt < req.max_repairs: msgs += [{"role": "assistant", "content": raw[:1000]}, {"role": "user", "content": "Fix schema errors and return ONLY valid JSON:\n- " + "\n- ".join(errs)}]
    fb_used = bool(req.allow_fallback and fallback_backend)
    if fb_used and fallback_backend is not None:
        attempts += 1; await emit("fallback", reason=last_errs[:3], status="triggered", error_count=len(last_errs))
        _, st, parsed, errs, flags = await call_val(fallback_backend, base, None, attempts, "fallback")
        if st in (VALID, SOFT_VIOLATION): return ExtractResponse(request_id=rid, status=st, extraction=parsed, soft_flags=flags, attempts=attempts, repaired=True, fallback_used=True, latency_ms=ms(t0), trace=trace)
        last_errs = errs
    return ExtractResponse(request_id=rid, status="DEGRADED", extraction=None, errors=last_errs, attempts=attempts, fallback_used=fb_used, latency_ms=ms(t0), trace=trace)
