"""In-process online serving regression gate (golden F1 + fault injection + HTTP/SSE contracts)."""
from __future__ import annotations

import asyncio, json, sys
from typing import Any
import httpx
from src.eval.field_scores import score_fields
from src.serving.app import create_app
from src.serving.cache_ratelimit import InMemoryStore
from src.serving.repair_loop import MockFaultBackend

_FIELDS = ("task_type", "modalities", "open_source", "claims_sota", "method_keywords", "benchmarks_soft")
_GOLD = [
    {"title": "Sparse Retrieval with GRPO", "abstract": "Text retrieval with 42.1 MRR@10 on MS MARCO. Code released.",
     "gold": {"task_type": "retrieval", "modalities": ["text"], "benchmarks": [{"name": "MS MARCO", "metric": "MRR@10", "value": 42.1}],
              "open_source": True, "claims_sota": False, "method_keywords": ["sparse retrieval", "GRPO", "reranking"], "one_line_summary": "Applies GRPO to sparse retrieval.", "limitation_mentioned": None}},
    {"title": "Vision-Language Agent Bench", "abstract": "Multimodal agent achieves 88.5 accuracy on WebArena, claiming SOTA.",
     "gold": {"task_type": "agent", "modalities": ["text", "image"], "benchmarks": [{"name": "WebArena", "metric": "accuracy", "value": 88.5}],
              "open_source": False, "claims_sota": True, "method_keywords": ["multimodal agent", "web navigation", "grounding"], "one_line_summary": "Evaluates a vision-language web agent.", "limitation_mentioned": "High latency."}},
]

async def run_regression_gate() -> dict[str, Any]:
    g0, g1 = json.dumps(_GOLD[0]["gold"]), json.dumps(_GOLD[1]["gold"])
    dup = '{"task_type":"agent","task_type":"retrieval","modalities":["text"],"benchmarks":[],"open_source":true,"claims_sota":false,"method_keywords":["a","b","c"],"one_line_summary":"s","limitation_mentioned":null}'
    be = MockFaultBackend([g0, g1, "{bad", g0, g0.replace('"retrieval"', '"bad_enum"'), g0, dup, g0, f"<answer>{g1}", g1, (0.15, "{}"), (0.15, "{}"), g0])
    api = create_app(backend=be, store=InMemoryStore(), step_timeout_s=0.05, rate_capacity=20.0, rate_refill_per_s=0.1)
    f1s, checks, first_passes = [], [], 0
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as c:
        for row, tag, rep in [(_GOLD[0], "c0", False), (_GOLD[1], "c1", False), (_GOLD[0], "json", True), (_GOLD[0], "enum", True), (_GOLD[0], "dup", True), (_GOLD[1], "tag", True)]:
            r = await c.post("/v1/extract", json={"title": f"{row['title']} [{tag}]", "abstract": row["abstract"], "max_repairs": 1, "allow_fallback": False})
            b = r.json(); checks.append(r.status_code == 200 and b["status"] == "VALID" and b["repaired"] is rep)
            if r.status_code == 200 and b["status"] == "VALID" and not b["repaired"] and not b.get("fallback_used"):
                first_passes += 1
            ex = b.get("extraction")
            sc = score_fields(ex, row["gold"]) if isinstance(ex, dict) else {k: 0.0 for k in _FIELDS}
            f1s.append(sum(sc[k] for k in _FIELDS) / len(_FIELDS))
        rd = await c.post("/v1/extract", json={"title": "Timeout", "abstract": "Triggers degradation.", "max_repairs": 1, "allow_fallback": False})
        checks.append(rd.status_code == 200 and rd.json()["status"] == "DEGRADED" and rd.json()["extraction"] is None)
        async with c.stream("POST", "/v1/extract/stream", json={"title": "SSE", "abstract": "Check stream frames."}) as sr:
            evs = [ln[7:].strip() for ln in (await sr.aread()).decode().splitlines() if ln.startswith("event: ")]
            checks.append(sr.status_code == 200 and "text/event-stream" in sr.headers.get("content-type", "") and "draft" in evs and evs[-1] == "done")
        r422, metrics = await c.post("/v1/extract", json={"title": "", "abstract": "bad"}), (await c.get("/metrics")).json()
    rl_api = create_app(backend=MockFaultBackend([g0, g0]), store=InMemoryStore(), rate_capacity=1.0, rate_refill_per_s=0.01)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=rl_api), base_url="http://test") as rc:
        await rc.post("/v1/extract", json={"title": "RL1", "abstract": "a"})
        r429 = await rc.post("/v1/extract", json={"title": "RL2", "abstract": "b"})
    f1, first_v, post_v = round(sum(f1s) / len(f1s), 4), round(first_passes / 6, 4), round(sum(checks[:6]) / 6, 4)
    gates = {"valid_rate_gate": post_v >= 0.98 and post_v >= first_v, "f1_gate": f1 >= 0.99, "fault_and_sse_gate": all(checks),
             "http_contract_gate": r422.status_code == 422 and r429.status_code == 429 and "retry-after" in {k.lower() for k in r429.headers}}
    return {"passed": all(gates.values()), "overall_f1": f1, "first_pass_valid_rate": first_v, "post_repair_valid_rate": post_v, "gates": gates, "metrics": metrics}

if __name__ == "__main__":
    rep = asyncio.run(run_regression_gate()); print(json.dumps(rep, indent=2, ensure_ascii=False)); sys.exit(0 if rep["passed"] else 1)
