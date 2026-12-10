# TRL Native Multi-Turn Parity & Honest Algorithm Ledger

> Baseline training stack in this repo is pinned to `trl==0.22.2` / `transformers==4.56.2` (`requirements-train.txt`) to keep the six-way holdout comparison reproducible without re-running GPU baselines. This document maps our custom `MultiTurnGRPOTrainer` / `MultiTurnRollout` design to TRL `v0.26–v1.20.0` native multi-turn APIs and states five algorithmic caveats plainly.

## 1. Four Structural Isomorphisms (This Repo vs. TRL `v0.26–v1.20.0`)

| Dimension | This Repo (`trl==0.22.2` custom wiring) | TRL Native (`v0.26–v1.20.0`) | Design Equivalence & Notes |
|---|---|---|---|
| **Dual-mask separation** | `completion_mask` preserves attention visibility over retrieved passages; `info_mask` zeroes environment/hint tokens in `loss_mask = completion_mask * info_mask` (`src/training/grpo_multiturn.py:208`) | `v0.26.0+` native `tool_mask` (`loss_mask = completion_mask * tool_mask`) | Identical mathematical formulation: retrieved `<information>` and hint tokens stay visible to forward attention (unbiased logprobs) while contributing zero policy gradient and zero KL. |
| **Action truncation & tag boundary protection** | `truncate_at_action()` stops at first `</search>` or `</answer>`; `<information>` truncation slices inner tokens only so `</information>` is never stripped; `TrajStats.final_answer` captures only model-generated `<answer>` turns (`src/training/multiturn_loop.py`) | Structured tool-call stop boundaries & turn-level assistant span tracking | Prevents hallucinated self-written observations, unclosed `<information>` drift, and cross-segment regex false matches against environment-injected hints. |
| **Isolated retrieval environment** | In-process `BM25Index.search(..., exclude_id=paper_id)` over 9,000 paper abstracts (`src/retrieval/bm25_index.py`) | `v0.29+` `environment_factory` (`reset(sample)` + deterministic tool execution) | Zero HTTP overhead during single-GPU rollout while blocking self-retrieval leakage (`exclude_id`); decoupled HTTP mode remains in `src/retrieval/service.py`. |
| **Action-level penalty shaping** | Three-state Pydantic verifier hard gate (`-1.0`) + layered action penalties (`penalty_no_search=0.8`, `penalty_no_answer=0.3`, `penalty_invalid=0.1`) | Custom reward / environment `get_reward` shaping | Resolves `#013` search-avoidance collapse (`0.2/0.5` -> `0.8/0.3`), stabilizing multi-turn protocol adherence. |

## 2. Five Honest Accounting Ledger Items

1. **`num_iterations=1` reduces GRPO to on-policy group-baseline REINFORCE + KL**:
   - Both single-turn and multi-turn runs use `trl==0.22.2` default `num_iterations=1` with `old_per_token_logps=None`, so `ratio = exp(logp - logp.detach()) == 1.0` everywhere.
   - Consequence: PPO clipping, clip-higher, and token- vs. sequence-level importance sampling are inactive in these runs; `loss_type="dapo"` only contributes token-level loss normalization.

2. **`disable_adapter()` reference KL debt**:
   - `grpo_multiturn.py` computes `ref_per_token_logps` under `unwrapped.disable_adapter()` with `beta=0.05`. That anchors KL to the **raw base model** (`Qwen3-4B-Instruct-2507`), not the SFT checkpoint—pulling RL updates back toward pre-SFT weights (also explaining the non-zero KL signal observed in `#010`).
   - Contrast TRL `v0.27` (PR `#4723`), which clones the SFT adapter as the reference policy; the clean fix for a future rerun is `beta=0.0` or merging the SFT LoRA into base weights before attaching a fresh RL LoRA.

3. **Decode/re-encode retokenization drift vs. TRL `#5242`**:
   - `multiturn_loop.py` decodes each turn's generated tokens to text, applies `truncate_at_action()`, and re-encodes with `self.tok(...)`. BPE boundary merges can introduce slight token-ID mismatch between rollout sampling and training forward passes.
   - TRL `v1.0.0` (PR `#5242`) addresses this with token-in/token-out multi-turn rollout continuity.

4. **Zero-variance group dynamic sampling trade-off**:
   - `trl==0.22.2` does not implement DAPO dynamic sampling; groups with zero reward variance (`std == 0`) remain in the batch and produce zero gradient weight. We mitigated this operationally with `temperature=1.2` and `group_dedup_mean` monitoring (`#009`).
   - Status note: source inspection through TRL `v1.15.0` confirmed logging of `frac_reward_zero_std` without native dynamic group filtering; whether `v1.16–v1.20.0` added native dynamic sampling has not been line-verified and is intentionally left unmarked.

5. **9,000-paper BM25 zero-retrieval-cost convergence to `1.00` search/sample**:
   - With `exclude_id` masking the target paper itself, the 9,000-abstract BM25 pool yields near-zero marginal information gain (`benchmarks` F1 `0.825` multi-turn vs. `0.823` single-turn) because required fields are largely self-contained in the input abstract.
   - Under `penalty_no_search=0.8`, `penalty_no_answer=0.3`, and zero search cost, issuing exactly one search before answering is the unique minimum-cost compliant equilibrium—demonstrating **behavioral shaping** of an agentic protocol rather than emergent adaptive "when-to-search" judgment.
