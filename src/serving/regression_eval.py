"""Offline holdout regression gate (versioned JSONL + fault injection + reward_v1 + HTTP/SSE contracts)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

from src.eval.field_scores import score_fields
from src.retrieval.bm25_index import BM25Index
from src.reward.reward_v1 import GATE_PENALTY, compute_reward
from src.serving.app import create_app
from src.serving.cache_ratelimit import InMemoryStore
from src.serving.repair_loop import ExtractRequest, MockFaultBackend, run_repair_loop

_FIELDS = ("task_type", "modalities", "open_source", "claims_sota", "method_keywords", "benchmarks_soft")
_DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "holdout_regression_sample.jsonl"
_FAULT_CYCLE = (
    "clean",
    "fenced",
    "broken_json",
    "dup_keys",
    "invalid_enum",
    "missing_field",
    "unclosed_tag",
    "unclosed_brace_tag",
    "multiturn_search",
)


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            raw = json.loads(line)
            if "gold" in raw:
                rows.append({
                    "id": str(raw.get("id", f"row-{idx}")),
                    "title": raw["title"],
                    "abstract": raw["abstract"],
                    "gold": raw["gold"],
                })
            elif "messages" in raw and len(raw["messages"]) >= 3:
                user_txt = raw["messages"][1]["content"]
                title, abstract = user_txt, ""
                if user_txt.startswith("Title:") and "\nAbstract:" in user_txt:
                    head, tail = user_txt.split("\nAbstract:", 1)
                    title, abstract = head[len("Title:"):].strip(), tail.strip()
                gold = raw["messages"][2]["content"]
                gold_obj = json.loads(gold) if isinstance(gold, str) else gold
                rows.append({
                    "id": str(raw.get("id", f"row-{idx}")),
                    "title": title,
                    "abstract": abstract,
                    "gold": gold_obj,
                })
            else:
                raise ValueError(f"unsupported dataset row format at line {idx + 1}")
    if not rows:
        raise ValueError(f"empty regression dataset: {path}")
    return rows


def _imperfect_valid_variant(gold: dict[str, Any], row_idx: int) -> dict[str, Any]:
    """Produce a realistic slightly imperfect extraction instead of blindly echoing gold."""
    cand = dict(gold)
    kws = list(gold.get("method_keywords") or [])
    if row_idx % 3 == 0 and len(kws) >= 3:
        kws[-1] = kws[-1] + " method"
        cand["method_keywords"] = kws
    cand["one_line_summary"] = f"Summary: {gold.get('one_line_summary', '')}".strip()
    return cand


def _require_prompt(
    reply: str,
    required: tuple[str, ...],
    forbidden: tuple[str, ...] = (),
):
    """Prompt-aware round-2 mock: only returns repaired output if repair/tool prompt contains expected diagnostics."""
    def _fn(messages: list[dict[str, str]]) -> str:
        last = messages[-1]["content"] if messages else ""
        if all(tok in last for tok in required) and not any(bad in last for bad in forbidden):
            return reply
        return "{}"
    return _fn


def _make_fault_case(row: dict[str, Any], idx: int) -> tuple[str, list[Any], str, bool]:
    """Return (fault_kind, mock_responses, mode, expect_repair)."""
    kind = _FAULT_CYCLE[idx % len(_FAULT_CYCLE)]
    gold = row["gold"]
    repaired_json = json.dumps(_imperfect_valid_variant(gold, idx), ensure_ascii=False)
    valid_json = json.dumps(gold, ensure_ascii=False)

    if kind == "clean":
        return kind, [repaired_json], "single", False
    if kind == "fenced":
        return kind, [f"```json\n{repaired_json}\n```"], "single", False
    if kind == "broken_json":
        return (
            kind,
            [
                repaired_json[:-1] + ", }",
                _require_prompt(repaired_json, ("Fix schema errors", "json_decode_error")),
            ],
            "single",
            True,
        )
    if kind == "dup_keys":
        dup = valid_json.replace('"task_type":', '"task_type": "other", "task_type":', 1)
        return (
            kind,
            [dup, _require_prompt(repaired_json, ("Fix schema errors", "duplicate_top_level_keys"))],
            "single",
            True,
        )
    if kind == "invalid_enum":
        bad_enum = json.dumps({**gold, "task_type": "unsupported_task"}, ensure_ascii=False)
        return (
            kind,
            [bad_enum, _require_prompt(repaired_json, ("Fix schema errors", "task_type", "literal_error"))],
            "single",
            True,
        )
    if kind == "missing_field":
        incomplete = {k: v for k, v in gold.items() if k != "limitation_mentioned"}
        return (
            kind,
            [
                json.dumps(incomplete, ensure_ascii=False),
                _require_prompt(repaired_json, ("Fix schema errors", "limitation_mentioned", "missing")),
            ],
            "single",
            True,
        )
    if kind == "unclosed_tag":
        return (
            kind,
            [f"<answer>{valid_json}", _require_prompt(repaired_json, ("Fix schema errors", "unclosed_answer_tag"))],
            "single",
            True,
        )
    if kind == "unclosed_brace_tag":
        return kind, [f"Draft {{partial note\n<answer>{repaired_json}</answer>"], "single", False
    # multiturn_search: unclosed '{' before <search>, then verify <information> (without self-title leak) -> <answer>
    query = " ".join((gold.get("method_keywords") or [row["title"]])[:2])
    return (
        kind,
        [
            f"Thinking {{unclosed <search>{query}</search>",
            _require_prompt(
                f"<answer>{repaired_json}</answer>",
                ("<information>", "</information>"),
                forbidden=(row["title"],),
            ),
        ],
        "multiturn",
        False,
    )


async def run_regression_gate(dataset_path: str | Path | None = None) -> dict[str, Any]:
    rows = load_dataset(dataset_path or _DEFAULT_DATASET)
    corpus = [
        {"id": r["id"], "title": r["title"], "abstract": r["abstract"]} for r in rows
    ] + [
        {"id": "ctx-neighbor-1", "title": "Related Passage Retrieval Study", "abstract": "Bi-encoder reranking benchmark comparison."},
        {"id": "ctx-neighbor-2", "title": "Verification and Agent Evaluation", "abstract": "Structured schema checks for reasoning agents."},
    ]
    index = BM25Index.build(corpus)

    first_rewards: list[float] = []
    post_rewards: list[float] = []
    f1s: list[float] = []
    fault_checks: list[bool] = []
    first_passes = 0
    post_passes = 0
    by_fault: dict[str, int] = {}

    for idx, row in enumerate(rows):
        kind, responses, mode, expect_repair = _make_fault_case(row, idx)
        by_fault[kind] = by_fault.get(kind, 0) + 1
        raw_first = responses[0]
        if kind == "unclosed_brace_tag":
            # Raw reasoning text contains an unclosed '{'; reward_v1 scores raw attempt
            raw_r = compute_reward(raw_first, row["gold"])["reward"]
        elif kind in ("multiturn_search", "unclosed_tag"):
            # Protocol-tag error / intermediate search turn has no valid final extraction yet
            raw_r = GATE_PENALTY
        else:
            raw_r = compute_reward(raw_first, row["gold"])["reward"]
        first_rewards.append(raw_r)

        be = MockFaultBackend(responses)
        req = ExtractRequest(
            paper_id=row["id"], title=row["title"], abstract=row["abstract"],
            mode=mode, max_repairs=2, max_turns=3, allow_fallback=False,
        )
        resp = await run_repair_loop(req, be, index=index)
        ok = resp.status in ("VALID", "SOFT_VIOLATION") and resp.repaired is expect_repair
        if kind == "multiturn_search":
            ret_evs = [e for e in resp.trace if e["stage"] == "retrieve"]
            ok = ok and len(ret_evs) == 1 and ret_evs[0]["status"] == "ok" and row["id"] not in ret_evs[0].get("hit_ids", [])
        if kind == "unclosed_tag":
            val_errs = [err for e in resp.trace if e["stage"] == "validate" for err in e.get("errors", [])]
            ok = ok and "unclosed_answer_tag" in val_errs
        if kind in ("broken_json", "dup_keys", "invalid_enum", "missing_field"):
            ok = ok and raw_r == GATE_PENALTY
        fault_checks.append(ok)
        if resp.status in ("VALID", "SOFT_VIOLATION"):
            post_passes += 1
            if not resp.repaired and not resp.fallback_used:
                first_passes += 1
            post_rewards.append(compute_reward(json.dumps(resp.extraction, ensure_ascii=False), row["gold"])["reward"])
            sc = score_fields(resp.extraction, row["gold"])
            f1s.append(sum(sc[k] for k in _FIELDS) / len(_FIELDS))
        else:
            post_rewards.append(GATE_PENALTY)
            f1s.append(0.0)

    # HTTP, SSE, DEGRADED non-caching, /health 503, and anti-spoofing 429 contracts
    g0 = json.dumps(rows[0]["gold"], ensure_ascii=False)
    be_http = MockFaultBackend([(0.15, "{}"), (0.15, "{}"), "{bad", g0])
    api = create_app(backend=be_http, store=InMemoryStore(), model_id="regression-v1", step_timeout_s=0.05, rate_capacity=20.0, rate_refill_per_s=0.1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as c:
        rd = await c.post("/v1/extract", json={"title": "Timeout", "abstract": "Triggers degradation.", "max_repairs": 1, "allow_fallback": False})
        deg_ok = rd.status_code == 200 and rd.json()["status"] == "DEGRADED" and rd.json()["extraction"] is None
        async with c.stream("POST", "/v1/extract/stream", json={"title": "SSE", "abstract": "Check stream frames.", "max_repairs": 1}) as sr:
            evs = [ln[7:].strip() for ln in (await sr.aread()).decode().splitlines() if ln.startswith("event: ")]
            sse_ok = sr.status_code == 200 and "text/event-stream" in sr.headers.get("content-type", "") and evs == ["draft", "validate", "repair", "validate", "done"]
        h_ok = (await c.get("/health")).json().get("model_id") == "regression-v1"
        r422 = await c.post("/v1/extract", json={"title": "", "abstract": "bad"})
        metrics = (await c.get("/metrics")).json()

    class _DownStore(InMemoryStore):
        mode = "redis"
        async def ping(self) -> bool:
            raise ConnectionError("redis down")

    down_api = create_app(backend=MockFaultBackend([g0]), store=_DownStore(), model_id="live-down-model")
    rl_api = create_app(backend=MockFaultBackend([g0, g0]), store=InMemoryStore(), rate_capacity=1.0, rate_refill_per_s=0.01)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=down_api), base_url="http://test") as dc:
        h503 = await dc.get("/health")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=rl_api), base_url="http://test") as rc:
        await rc.post("/v1/extract", json={"title": "RL1", "abstract": "a"}, headers={"x-client-id": "spoof-1"})
        r429 = await rc.post("/v1/extract", json={"title": "RL2", "abstract": "b"}, headers={"x-client-id": "spoof-2"})

    n = len(rows)
    overall_f1 = round(sum(f1s) / n, 4)
    first_v = round(first_passes / n, 4)
    post_v = round(post_passes / n, 4)
    avg_first_r = round(sum(first_rewards) / n, 4)
    avg_post_r = round(sum(post_rewards) / n, 4)
    gates = {
        "valid_rate_gate": post_v >= 0.95 and post_v > first_v,
        "reward_lift_gate": avg_post_r >= 0.85 and avg_post_r > avg_first_r,
        "f1_gate": overall_f1 >= 0.90,
        "fault_and_sse_gate": all(fault_checks) and deg_ok and sse_ok,
        "http_contract_gate": (
            r422.status_code == 422
            and r429.status_code == 429
            and "retry-after" in {k.lower() for k in r429.headers}
            and h_ok
            and h503.status_code == 503
            and h503.json().get("model_id") == "live-down-model"
        ),
    }
    return {
        "harness_mode": "offline_synthetic_fault_contract",
        "note": "Offline deterministic fault-injection & HTTP/SSE contract gate (not live-LLM holdout eval)",
        "passed": all(gates.values()),
        "samples": n,
        "fault_counts": by_fault,
        "overall_f1": overall_f1,
        "first_pass_valid_rate": first_v,
        "post_repair_valid_rate": post_v,
        "avg_first_reward": avg_first_r,
        "avg_post_reward": avg_post_r,
        "gates": gates,
        "metrics": metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run offline synthetic fault-injection & HTTP/SSE contract regression gate.")
    ap.add_argument("--dataset", default=str(_DEFAULT_DATASET), help="Path to JSONL holdout dataset.")
    args = ap.parse_args()
    rep = asyncio.run(run_regression_gate(args.dataset))
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
