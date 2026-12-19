"""Online Pydantic Schema Repair Loop with bounded multi-turn search, timeout, cancel, fallback, and redaction."""
from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import uuid
from typing import Any, Awaitable, Callable, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.data.to_sft_format import STUDENT_SYSTEM
from src.retrieval.bm25_index import BM25Index, _tokenize, format_passages
from src.reward.reward_v1 import extract_json_str, has_duplicate_top_level_keys
from src.schema_model import INVALID, SOFT_VIOLATION, VALID, validate_extraction
from src.training.grpo_train_mt import MT_PROTOCOL_SUFFIX

_SECRET_KEY_RE = re.compile(r"(api[_-]?key|token|secret|password|authorization)", re.I)
_SECRET_VAL_RE = re.compile(r"(?i)(Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|(?:api[_-]?key|token|secret|password)\s*[:=]\s*\S+)")
_PROTOCOL_TAGS = ("<answer>", "</answer>", "<search>", "</search>", "<information>", "</information>")
MAX_RAW_CHARS = 65536


class ExtractRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    paper_id: str | None = None
    title: str = Field(..., min_length=1, max_length=512)
    abstract: str = Field(..., min_length=1, max_length=8000)
    mode: Literal["single", "multiturn"] = "single"
    max_repairs: int = Field(default=2, ge=0, le=3)
    max_turns: int = Field(default=3, ge=1, le=6)
    allow_fallback: bool = True
    bypass_cache: bool = False


class ExtractResponse(BaseModel):
    request_id: str
    status: Literal["VALID", "SOFT_VIOLATION", "DEGRADED"]
    extraction: dict[str, Any] | None = None
    errors: list[str] = []
    soft_flags: list[str] = []
    cached: bool = False
    attempts: int = 0
    repaired: bool = False
    fallback_used: bool = False
    latency_ms: float = 0.0
    trace: list[dict[str, Any]] = []


class ExtractorBackend(Protocol):
    async def generate(self, messages: list[dict[str, str]], *, timeout_s: float) -> str: ...


class OpenAICompatBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 15.0,
        max_tokens: int = 1024,
        client: httpx.AsyncClient | None = None,
    ):
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self._client = client or httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_s)

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        timeout_s: float,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = await self._client.post("/chat/completions", headers=headers, timeout=timeout_s, json=payload)
        r.raise_for_status()
        return str(r.json()["choices"][0]["message"]["content"])

    async def aclose(self) -> None:
        await self._client.aclose()


class MockFaultBackend:
    def __init__(self, responses: list[Any], default: str = ""):
        self._queue, self._default, self.calls = list(responses), default, []

    async def generate(self, messages: list[dict[str, str]], *, timeout_s: float) -> str:
        self.calls.append(messages)
        item = self._queue.pop(0) if self._queue else self._default
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], (int, float)):
            await asyncio.sleep(item[0])
            item = item[1]
        if isinstance(item, BaseException):
            raise item
        out = item(messages) if callable(item) else item
        return str(await out if inspect.isawaitable(out) else out)


def redact_trace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: "[REDACTED]" if _SECRET_KEY_RE.search(str(k)) else redact_trace(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_trace(x) for x in obj]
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


def _build_brace_matches(s: str) -> dict[int, int]:
    """Map balanced '{' indices to matching '}' indices, skipping unclosed braces."""
    def _pass(offset: int) -> tuple[dict[int, int], int | None]:
        in_str, esc, last_quote = False, False, None
        stack: list[int] = []
        matches: dict[int, int] = {}
        for idx in range(offset, len(s)):
            ch = s[idx]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                if not in_str:
                    last_quote = idx
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    stack.append(idx)
                elif ch == "}" and stack:
                    matches[stack.pop()] = idx
        return matches, (last_quote if in_str else None)

    matches, stray_quote = _pass(0)
    if stray_quote is not None:
        tail_matches, _ = _pass(stray_quote + 1)
        matches.update(tail_matches)
    return matches


def _scan_protocol_tags(s: str) -> dict[str, Any]:
    """Scan action tags outside valid JSON objects; unclosed '{' never swallows later tags."""
    matches = _build_brace_matches(s)
    ans_start: int | None = None
    search_start: int | None = None
    answers: list[str] = []
    searches: list[str] = []
    first_action: str | None = None
    has_other = False
    json_checks = 0
    i, n = 0, len(s)
    while i < n:
        if s[i] == "{":
            end = matches.get(i)
            if end is not None and json_checks < 32:
                span = s[i : end + 1]
                if span[1:-1].lstrip().startswith('"') and any(t in span for t in _PROTOCOL_TAGS):
                    json_checks += 1
                    try:
                        parsed = json.loads(span)
                    except (json.JSONDecodeError, ValueError, RecursionError):
                        parsed = None
                    if isinstance(parsed, dict):
                        i = end + 1
                        continue
            i += 1
            continue
        if s.startswith("<answer>", i):
            if ans_start is not None or search_start is not None:
                err = "unclosed_answer_tag" if ans_start is not None else "unclosed_search_tag"
                return {"error": err, "answers": [], "searches": [], "first_action": first_action, "has_other": has_other}
            ans_start = i + len("<answer>")
            first_action = first_action or "answer"
            i = ans_start
            continue
        if s.startswith("</answer>", i):
            if ans_start is None:
                return {"error": "unclosed_answer_tag", "answers": [], "searches": [], "first_action": first_action, "has_other": has_other}
            answers.append(s[ans_start:i].strip())
            ans_start = None
            i += len("</answer>")
            continue
        if s.startswith("<search>", i):
            if search_start is not None or ans_start is not None:
                err = "unclosed_search_tag" if search_start is not None else "unclosed_answer_tag"
                return {"error": err, "answers": [], "searches": [], "first_action": first_action, "has_other": has_other}
            has_other = True
            search_start = i + len("<search>")
            first_action = first_action or "search"
            i = search_start
            continue
        if s.startswith("</search>", i):
            if search_start is None:
                return {"error": "unclosed_search_tag", "answers": [], "searches": [], "first_action": first_action, "has_other": has_other}
            searches.append(s[search_start:i].strip())
            search_start = None
            i += len("</search>")
            continue
        for info_tag in ("<information>", "</information>"):
            if s.startswith(info_tag, i):
                has_other = True
                i += len(info_tag)
                break
        else:
            i += 1
    if ans_start is not None:
        return {"error": "unclosed_answer_tag", "answers": [], "searches": [], "first_action": first_action, "has_other": has_other}
    if search_start is not None:
        return {"error": "unclosed_search_tag", "answers": [], "searches": [], "first_action": first_action, "has_other": has_other}
    return {"error": None, "answers": answers, "searches": searches, "first_action": first_action, "has_other": has_other}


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
        scan = _scan_protocol_tags(s)
        if scan["error"]:
            return INVALID, None, [scan["error"]], []
        if scan["answers"]:
            body = scan["answers"][-1]
        elif scan["has_other"]:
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


def _invoke_generate(
    be: ExtractorBackend,
    msgs: list[dict[str, str]],
    *,
    timeout_s: float,
    max_tokens: int,
    response_format: dict[str, Any] | None,
) -> Awaitable[str]:
    kwargs: dict[str, Any] = {"timeout_s": timeout_s}
    try:
        params = inspect.signature(be.generate).parameters
        accepts_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if accepts_var or "max_tokens" in params:
            kwargs["max_tokens"] = max_tokens
        if response_format is not None and (accepts_var or "response_format" in params):
            kwargs["response_format"] = response_format
    except (TypeError, ValueError):
        pass
    return be.generate(msgs, **kwargs)


async def _await_step(coro: Awaitable[Any], timeout_s: float, cancel: asyncio.Event | None) -> Any:
    if cancel and cancel.is_set():
        if inspect.iscoroutine(coro):
            coro.close()
        raise asyncio.CancelledError("cancelled")
    task = asyncio.ensure_future(coro)
    if not cancel:
        return await asyncio.wait_for(task, timeout=timeout_s)
    watch = asyncio.create_task(cancel.wait())
    try:
        done, _ = await asyncio.wait({task, watch}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return task.result()
        raise asyncio.CancelledError("cancelled") if watch in done else asyncio.TimeoutError(f"timeout>{timeout_s}s")
    finally:
        for t in (task, watch):
            if not t.done():
                t.cancel()
        await asyncio.gather(task, watch, return_exceptions=True)


async def run_repair_loop(
    req: ExtractRequest,
    backend: ExtractorBackend,
    *,
    fallback_backend: ExtractorBackend | None = None,
    index: BM25Index | None = None,
    step_timeout_s: float = 10.0,
    max_tokens: int = 1024,
    cancel_event: asyncio.Event | None = None,
    on_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    request_id: str | None = None,
) -> ExtractResponse:
    t0 = time.perf_counter()
    rid = request_id or uuid.uuid4().hex[:12]
    trace: list[dict[str, Any]] = []
    ms = lambda s: round((time.perf_counter() - s) * 1000, 2)
    resp_fmt = {"type": "json_object"} if req.mode == "single" else None

    async def emit(stage: str, **data: Any) -> None:
        if cancel_event and cancel_event.is_set():
            raise asyncio.CancelledError("cancelled")
        entry = redact_trace({"stage": stage, **data})
        trace.append(entry)
        if on_event:
            await on_event(stage, entry)

    async def call_step(
        be: ExtractorBackend, msgs: list[dict[str, str]], stage: str | None, attempt: int, tag: str, validate: bool = True
    ) -> tuple[str, str, dict | None, list[str], list[str], bool]:
        ts = time.perf_counter()
        failed = False
        try:
            raw = await _await_step(
                _invoke_generate(be, msgs, timeout_s=step_timeout_s, max_tokens=max_tokens, response_format=resp_fmt),
                step_timeout_s,
                cancel_event,
            )
            st, p, e, f = _parse_validate(raw) if validate else ("PENDING", None, [], [])
        except Exception as exc:
            failed = True
            raw, st, p, e, f = "", INVALID, None, [_classify_upstream_error(tag, exc)], []
        if stage:
            await emit(stage, attempt=attempt, bytes=len(raw.encode("utf-8", "ignore")), elapsed_ms=ms(ts), status=st, error_count=len(e))
        if validate or failed:
            await emit("validate", attempt=attempt, elapsed_ms=ms(ts), status=st, errors=e, soft_flags=f, error_count=len(e))
        return raw, st, p, e, f, failed

    async def run_retrieve(query: str) -> str:
        ts = time.perf_counter()
        if index is None:
            await emit("retrieve", elapsed_ms=ms(ts), query=query[:200], hit_ids=[], status="unavailable", error_count=0)
            return "No retrieval index is available. Provide your final JSON inside <answer>...</answer>."
        try:
            hits = await _await_step(asyncio.to_thread(index.search, query, 3, req.paper_id), step_timeout_s, cancel_event)
            await emit("retrieve", elapsed_ms=ms(ts), query=query[:200], hit_ids=[h["id"] for h in hits], status="ok", error_count=0)
            return format_passages(hits) if hits else "No relevant documents found."
        except Exception as exc:
            err_code = "retrieve_timeout" if isinstance(exc, asyncio.TimeoutError) else "retrieve_failed"
            await emit("retrieve", elapsed_ms=ms(ts), query=query[:200], status="error", error_count=1, error=err_code)
            return "Retrieval temporarily unavailable."

    sys_prompt = STUDENT_SYSTEM + MT_PROTOCOL_SUFFIX if req.mode == "multiturn" else STUDENT_SYSTEM
    base = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Title: {req.title}\nAbstract: {req.abstract}"}]
    msgs, attempts, last_errs, repairs_used = list(base), 0, [], 0
    prefetched: tuple[str, str, dict | None, list[str], list[str]] | None = None

    if req.mode == "multiturn":
        exhausted = False
        for turn in range(req.max_turns):
            attempts += 1
            stage = "draft" if attempts == 1 else "turn"
            raw, _, _, errs, _, failed = await call_step(backend, msgs, stage, attempts, "backend", validate=False)
            if failed:
                prefetched = (raw, INVALID, None, errs, [])
                break
            if not isinstance(raw, str) or len(raw) > MAX_RAW_CHARS:
                st, p, e, f = _parse_validate(raw)
                await emit("validate", attempt=attempts, elapsed_ms=0.0, status=st, errors=e, soft_flags=f, error_count=len(e))
                prefetched = (raw if isinstance(raw, str) else "", st, p, e, f)
                break
            scan = _scan_protocol_tags(raw)
            if scan["first_action"] == "search" and scan["searches"] and not scan["error"]:
                query = scan["searches"][0].strip()
                if not _tokenize(query):
                    e = ["empty_search_query"]
                    await emit("validate", attempt=attempts, elapsed_ms=0.0, status=INVALID, errors=e, soft_flags=[], error_count=1)
                    prefetched = (raw, INVALID, None, e, [])
                    break
                if turn == req.max_turns - 1:
                    last_errs = ["max_turns_exceeded"]
                    await emit("validate", attempt=attempts, elapsed_ms=0.0, status=INVALID, errors=last_errs, soft_flags=[], error_count=1)
                    exhausted = True
                    break
                obs = await run_retrieve(query)
                note = "\nThis is your final turn. Provide your final JSON inside <answer>...</answer>." if turn + 2 == req.max_turns else ""
                msgs += [
                    {"role": "assistant", "content": f"<search>{query}</search>"},
                    {"role": "user", "content": f"<information>{obs}</information>{note}"},
                ]
                continue
            st, p, e, f = _parse_validate(raw)
            await emit("validate", attempt=attempts, elapsed_ms=0.0, status=st, errors=e, soft_flags=f, error_count=len(e))
            prefetched = (raw, st, p, e, f)
            break
        if exhausted:
            prefetched = None

    if req.mode == "single" or prefetched is not None:
        if prefetched is not None:
            raw, st, parsed, errs, flags = prefetched
            if st in (VALID, SOFT_VIOLATION):
                return ExtractResponse(
                    request_id=rid, status=st, extraction=parsed, soft_flags=flags,
                    attempts=attempts, repaired=False, latency_ms=ms(t0), trace=trace,
                )
            last_errs = errs
            if repairs_used < req.max_repairs:
                wrap = " inside <answer>...</answer>" if req.mode == "multiturn" else ""
                msgs += [
                    {"role": "assistant", "content": raw[:1000]},
                    {"role": "user", "content": f"Fix schema errors and return ONLY valid JSON{wrap}:\n- " + "\n- ".join(errs)},
                ]
        start_rep = 0 if req.mode == "single" else 1
        max_iter = req.max_repairs + 1
        for idx in range(start_rep, max_iter):
            attempts += 1
            is_repair = idx > 0
            if is_repair:
                repairs_used += 1
            raw, st, parsed, errs, flags, _ = await call_step(
                backend, msgs, "draft" if attempts == 1 else "repair", attempts, "backend", validate=True
            )
            if st in (VALID, SOFT_VIOLATION):
                return ExtractResponse(
                    request_id=rid, status=st, extraction=parsed, soft_flags=flags,
                    attempts=attempts, repaired=is_repair, latency_ms=ms(t0), trace=trace,
                )
            last_errs = errs
            if idx < req.max_repairs:
                wrap = " inside <answer>...</answer>" if req.mode == "multiturn" else ""
                msgs += [
                    {"role": "assistant", "content": raw[:1000]},
                    {"role": "user", "content": f"Fix schema errors and return ONLY valid JSON{wrap}:\n- " + "\n- ".join(errs)},
                ]

    fb_used = bool(req.allow_fallback and fallback_backend)
    if fb_used and fallback_backend is not None:
        attempts += 1
        await emit("fallback", reason=last_errs[:3], status="triggered", error_count=len(last_errs))
        _, st, parsed, errs, flags, _ = await call_step(fallback_backend, base, None, attempts, "fallback", validate=True)
        if st in (VALID, SOFT_VIOLATION):
            return ExtractResponse(
                request_id=rid, status=st, extraction=parsed, soft_flags=flags,
                attempts=attempts, repaired=True, fallback_used=True, latency_ms=ms(t0), trace=trace,
            )
        last_errs = errs
    return ExtractResponse(
        request_id=rid, status="DEGRADED", extraction=None, errors=last_errs,
        attempts=attempts, fallback_used=fb_used, latency_ms=ms(t0), trace=trace,
    )
