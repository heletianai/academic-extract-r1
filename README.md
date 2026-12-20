# AcademicExtract-R1

Python 3.12，先装 requirements-dev.txt。以下只跑 CPU 测试、静态检查和合成故障回归，跳过两份依赖 torch 的测试，不测真实模型。

```bash
unset REDIS_URL
python -m pytest -q tests --ignore=tests/test_gen_predictions_mt.py --ignore=tests/test_multiturn_loop.py
python scripts/check_simplicity.py
python -m src.serving.regression_eval
```

> **TL;DR**: End-to-end single-GPU (RTX 4090) post-training and production serving pipeline for structured academic metadata extraction on `Qwen3-4B + LoRA` (SFT -> single-turn GRPO -> multi-turn agentic GRPO).
> Historical six-way results on 200 teacher-labeled examples include SFT 0.9010, single-turn GRPO 0.9044 and multi-turn GRPO 0.8932. Current rescoring is unavailable.
> One three-state Pydantic validator (`src/schema_model.py`) is shared across distillation filtering, RLVR hard gating, holdout evaluation, and an online `FastAPI + SSE` schema repair service (`src/serving/`).
> Honest scope: abstract-only BM25 retrieval yields near-zero marginal information gain (`benchmarks` `0.825` vs `0.823`), and ceiling is bounded by distilled GT noise (`0.9753` teacher self-consistency).
> Full framework parity & algorithm accounting vs. TRL `v0.26–v1.20.0` are documented in [docs/trl-native-parity.md](docs/trl-native-parity.md).

单卡 Qwen3-4B + LoRA 学术元数据抽取，比较 SFT、单轮 GRPO 和多轮检索。

## 六方历史结果（未按当前规则重评）

勘误：同一批 200 条的 mt_sft 记录为 valid 93.5%、answered 0.91，按显示值折算约 187 对 182。旧实现 97a150a 从整段轨迹取答案，纠错提示可能补闭合标签。a3a1500 起只取已作答的 final_answer。各次运行实际 scorer SHA 与受影响条数未核实。

| 对照方 | overall F1 (holdout 200) | 95% CI |
|---|---|---|
| Qwen3-4B base few-shot | 0.6713 | — |
| + SFT（8,648 条蒸馏数据） | 0.9010 | [0.889, 0.913] |
| + 单轮 GRPO | 0.9044 | [0.892, 0.917] |
| SFT + 多轮协议（未训练） | 0.7789 | [0.739, 0.813] |
| **+ 多轮 Agentic GRPO** | **0.8932** | [0.875, 0.909] |
| API 教师上界（自一致性）* | 0.9753 | [0.964, 0.984] |

\* 教师（DeepSeek-V3）同配置对自己蒸馏出的 GT 重放，是**自一致性上界**（"教师即天花板"的显式化），不是独立能力数字；它与 1.0 的 2.5pp 缺口就是本任务的噪声地板。

![六方对照](docs/figures/fig1-sixway-comparison.png)

**历史分差（原口径）**

> 单轮 0.901 → 塞进多轮协议未训练 0.779 → 多轮 GRPO 训练后 0.893
> **多轮协议成本 −12.2pp**（未训模型动作错误 1.03 次/条、9% 不作答）
> 多轮两组相差 +11.4pp。缺少原始逐条轨迹，当前口径下的差值和置信区间未知。

## 全项目最有信息量的一张图

![行为塌缩 vs 修复](docs/figures/fig2-collapse-vs-fix.png)

同模型、同数据、同框架，**只改两个 reward 数字**（action penalty 0.2/0.5 → 0.8/0.3）：左边模型在 warmup 结束后 6 步内学会"永不检索"（search avoidance，[Search-R1++](https://arxiv.org/abs/2602.19526) 报告的 answer avoidance 的镜像），右边行为精确收敛到定价点——检索率 100%、作答率 100%、平均检索**恰好 1.00 次/条**。reward 工程就是行为工程，完整复盘见 [docs/incidents.md#013](docs/incidents.md)。

## 任务与动机

自建 Academic RA 系统的抽取组件依赖商用 API，三个痛点：成本、延迟（P50 6.94s）、数据出域。将"论文六字段元数据抽取"（含 benchmarks 三元组难字段：`(benchmark, metric, value)`）定义为可验证任务，用 4B 小模型 + LoRA 自训替换——**高频、固定 schema、数据敏感的场景自训小模型，知识与判断密集的环节调 API**，这是本项目用数字换来的选型结论（学生-教师 gap 主要在 GT 质量而非模型容量）。

## 方法

### 1. 可溯源数据管线（合成即验证）

```
arXiv 官方接口 24.9 万篇 → 时间窗过滤（id 前缀 ≥2507，防 cutoff 污染）→ 分层抽样 9,000 篇
→ DeepSeek-V3 蒸馏（temp0，INVALID 升温重试）
→ schema validator 复用为 rejection filter（拒收 121 条全留痕）
→ grounding 五类自动核对（grounding 可疑标记率 12.5%，异构盲审外推硬错误约 2%：占位三元组 / 模态过度外推为两大系统性错误）
→ 先切分 train / holdout 200（人工核验壳取自 holdout）
→ 13-gram 检查原训练集，重叠率 <2% 才剔除命中并训练
```

蒸馏全程 ¥5.85（9,482 请求 / 19.01M tokens）。数据 scaling 五点 0.872→0.901 边际递减但未饱和（fig4）。

### 2. 分层可验证 reward（validator 三位一体）

同一个 schema validator 在三处复用：**数据合成的 rejection filter ＝ 训练的 reward 硬门控 ＝ 评测器**——合成即验证、训练即评测，verifier-as-reward 贯穿全链路。

reward 结构：合法 JSON / 重复键 / 键齐全三重硬门控 → 字段级 F1 按类型分派（枚举 exact / 列表 bipartite 匹配 / 布尔）→ benchmarks 三元组 F1 权重 3× → action-level penalty（多轮）。针对 Search-R1++ 实测"检索任务 GRPO 最不稳、纯 F1 训崩"的稳定化设计——**该风险在本项目真实发生（#013）并被系统性修复**。

### 3. 多轮 Agentic 升级与 retrieved-token loss mask

单轮抽取升级为多轮检索-抽取 loop：信息充分性判断 → BM25 检索 9,000 篇本地库（exclude_id 屏蔽论文自身防泄漏捷径）→ 再抽取 → schema 自检收针。Search-R1 状态机三函数单卡 TRL 化移植：动作协议解析 / 截断防幻觉续写（保护 `</information>` 闭合标签）/ 非法动作纠错不终止 / active_mask 批内轨迹管理 / 最后一轮强制收针。

**TRL 接线的关键坑**：TRL 0.22 的 `completion_mask` 双职耦合（loss 加权 + attention 拼接）——直接把检索段置 0 会同时屏蔽 attention，导致 logprob 口径漂移、importance ratio 有偏。正确做法是**双 mask 分离**：`completion_mask` 保留 attention 语义，新增 `info_mask` 单独管 loss（retrieved token 不入梯度、attention 可见），mask 位置逐 token 单测 + 可视化断言。施工图：[docs/stage-c-trl-wiring.md](docs/stage-c-trl-wiring.md)；与 TRL `v0.26–v1.20.0` 原生多轮的 4 项结构同构及 5 项诚实口径账本见 [docs/trl-native-parity.md](docs/trl-native-parity.md)。

### 4. 三段论瓶颈定位

- 单轮 GRPO +0.34pp（CI 重叠）但实质改写 72% 输出、净胜仅 7 → **排除对齐瓶颈**（撞到 reward 语义区分度天花板，GT 噪声字段 method_keywords 是赢输主战场）；
- 多轮检索 benchmarks 字段 0.825 vs 单轮 0.823 持平 → **排除信息瓶颈**（检索信息增量 ≈ 0）；
- 教师 temp0 重放自己只有 0.9753 → **天花板锁定在蒸馏 GT 噪声**。

## 训练全程监控

![多轮 GRPO 训练监控](docs/figures/fig3-mtgrpo-training.png)
![SFT 与数据 scaling](docs/figures/fig4-sft-scaling.png)

每条监控线都抓获过真实事故：组内去重率（#009 advantage 衰减）、adapter md5（#010 权重空转）、std/熵/行为率（#013 行为塌缩）、gate 明细（#012 schema 缺字段）。

## 事故簿（六条完整留痕）

真实训练不是曲线一路向上。六条 GPU 期事故的现象 → 怀疑链 → 实锤 → 根因 → 修复全程记录在 **[docs/incidents.md](docs/incidents.md)**：

| # | 一句话 |
|---|---|
| #008 | TRL 0.22 隐式要求 reward callable 带 `__name__`，90 秒冒烟关卡抓崩 |
| #009 | 高置信 prompt 采样收敛 → 组内 advantage 归零，升温 1.2 对症 |
| #010 | **GRPO 500 步权重全程空转**：md5 实锤链 + KL 全程假信号（PEFT ref=base） |
| #011 | unsloth GRPO patch 慢路态切换失守 → 原生 TRL+PEFT 重实现反而更快 |
| #012 | MT prompt 从截断输出抄 schema 漏 1 字段 → gate 率 100% |
| #013 | **penalty 天平失衡 6 步训出"永不检索"** → 两个数字消融 → 行为 100% 收敛 |

Phase 0 数据线事故（#001–#007，含 arXiv OAI 时间字段不可靠、教师系统性幻觉两类等）见 [runs/issues-log.md](runs/issues-log.md)。

## 在线生产服务层与回归门禁（`src/serving/`）

同一套三态 Pydantic 校验器（`src/schema_model.py`）与重复键/JSON 提取器（`src/reward/reward_v1.py`）直接下沉到在线生产服务层（`src/serving/` 共 1,249 代码行 / 1,391 总行，无 GPU 依赖即可本地全测，生产态直连 `vLLM` / OpenAI 兼容端点）：

- **Schema Repair Loop（`src/serving/repair_loop.py`）**：与训练侧单一真相源复用 `STUDENT_SYSTEM` 及 `MT_PROTOCOL_SUFFIX`（防 prompt 漂移重演 #012）；向 OpenAI 兼容端点显式透传 `max_tokens`（仅 `single` 模式附带 `response_format={"type":"json_object"}`）；`multiturn` 为真正有界的 `<search>` -> `<information>` -> `<answer>` 多轮循环（仅在模型输出 `<search>` 时触发 BM25 `exclude_id` 检索，支持 `max_turns` 收敛）；协议标签扫描跳过未闭合 `{` 防止吞没后续标签；支持每步 `asyncio.wait_for` 超时与 `cancel_event` 实时取消、顶层重复键拦截、字段路径精准修复、最多 1 次 `fallback_backend` 兜底、`DEGRADED` 显式降级以及 `trace` 凭据脱敏。
- **幂等缓存与原子限流（`src/serving/cache_ratelimit.py`）**：内容哈希键 `r1:extract:v2:{sha256(model_id, mode, title, abstract, paper_id, max_repairs, allow_fallback, retrieval_index_version, max_turns)}`（按检索索引版本隔离缓存，仅缓存 `VALID` / `SOFT_VIOLATION`，绝不缓存 `DEGRADED`）；内嵌 4 条 Redis Lua 脚本（`TOKEN_BUCKET_LUA`、`RELEASE_LOCK_LUA`、`RENEW_LOCK_LUA`、`SET_CACHE_IF_OWNER_LUA`），并由 `tests/test_redis_lua.py` 经 `fakeredis[lua]`（`lupa` C-Lua 5.1）及 CI `redis:7-alpine` 实测；未配置 `REDIS_URL` 时降级至有界 LRU + 有界 `_locks` 的 `InMemoryStore`。
- **FastAPI + SSE 与可观测性（`src/serving/app.py`）**：内置 `lifespan` 退出清理（安全关闭 backend/fallback/store 客户端）；限流键默认绑定对端 IP（不盲信任意 `x-client-id` 防绕过，支持显式配置可信 API Key 隔离桶）；`asyncio.Semaphore(max_concurrency=8)` 并发保护；提供 `POST /v1/extract`、`POST /v1/extract/stream`（断连自动取消上游任务并释放信号量）、`GET /health`（返回运行时真实 `model_id` 与主动 Redis 探测，异常返回 HTTP `503` degraded）及 `GET /metrics`（`cache_hits` 与 `compute_requests` 分离，0ms 缓存命中不污染延迟分位与 `first_pass_valid_rate`）。
- **离线故障注入契约门禁与简洁度门禁（`src/serving/regression_eval.py` / `scripts/check_simplicity.py`）**：默认加载版本化样本集 `tests/fixtures/holdout_regression_sample.jsonl`（24 条多样化摘要 + gold schema，支持 `--dataset` 覆盖），以 `offline_synthetic_fault_contract` 模式对畸形 JSON、重复键、非法枚举、缺字段、未闭合标签、未闭合 `{` 混排标签、多轮 `<search>` 恢复与超时降级做确定性故障注入，并在二轮修复桩中**强校验修复 Prompt 必须包含精确诊断标签与无自身泄漏的 `<information>`**（区别于需 GPU/vLLM 的真模型 holdout F1 `0.9044 / 0.8932`）；复用 `reward_v1.compute_reward` 与 `field_scores.score_fields` 强制校验 5 项发版闸门；`scripts/check_simplicity.py` 基于 Python AST 校验 LOC、嵌套深度与禁用依赖边界（禁止引入 `mcp` / `opentelemetry`）。

```bash
# 1. 纯 CPU 单元测试（含 lupa C-Lua 5.1 实测）、简洁度门禁与回归门禁（零 GPU / 零 Redis 依赖）
pip install -r requirements-dev.txt
unset REDIS_URL
python -m pytest -q tests --ignore=tests/test_gen_predictions_mt.py --ignore=tests/test_multiturn_loop.py
python scripts/check_simplicity.py
python -m src.serving.regression_eval

# 2. 启动在线服务（可选设置 SERVING_BASE_URL / SERVING_MODEL / SERVING_API_KEY / SERVING_TRUSTED_API_KEYS / REDIS_URL）
uvicorn src.serving.app:app --host 127.0.0.1 --port 8080

# 3. 同步抽取与 SSE 流式调用示例
curl -s http://127.0.0.1:8080/v1/extract \
  -H "Content-Type: application/json" \
  -d '{"title":"Sparse Retrieval with GRPO","abstract":"Achieves 42.1 MRR@10 on MS MARCO. Code released."}'

curl -N http://127.0.0.1:8080/v1/extract/stream \
  -H "Content-Type: application/json" \
  -d '{"title":"Sparse Retrieval with GRPO","abstract":"Achieves 42.1 MRR@10 on MS MARCO.","mode":"single"}'
```

## 新实验（联网采集、付费蒸馏和教师评测、GPU 训练）

在仓库根目录用 Bash 连续运行。先准备 requirements-dev.txt、requirements-train.txt 和指向本地 Qwen3-4B-Instruct-2507 的绝对路径 BASE。采集和蒸馏会续写，使用空数据目录。

```bash
set -euo pipefail
[[ ${BASE:?} = /* && -d "$BASE" ]]
[[ ! -e data/raw && ! -e data/processed ]]
# 数据管线（无 GPU，需 DEEPSEEK_API_KEY 环境变量）
python -m src.data.harvest_arxiv        # arXiv 采集
python -m src.data.filter_papers --sample 9000
D=data/processed
[[ $(wc -l < "$D/papers_pool.jsonl") -eq 9000 ]]
python -m src.data.distill
python -m src.data.to_sft_format --holdout 200
python -m src.data.decontaminate --apply
R=$(mktemp -d "$PWD/data/run.XXXXXXXX")
G="$D/holdout.jsonl"
python -m scripts.build_retrieval_index --source "$D/papers_pool.jsonl" --out "$R/index"

adapter() { [[ $# == 1 && -d "$1" ]] && printf '%s\n' "$1"; }
python -m src.training.sft_train --model "$BASE" --output "$R/sft"
S=$(adapter "$R"/sft/sft-*/lora)
common=(--base-model "$BASE" --sft-lora "$S" --temperature 1.2)
python -m src.training.grpo_train --no-unsloth "${common[@]}" --max-steps 500 --output "$R/st"
python -m src.training.grpo_train_mt "${common[@]}" --index-dir "$R/index" --batch-size 4 --grad-accum 8 --save-steps 50 --max-steps 250 --output "$R/mt"
A=$(adapter "$R"/st/grpo-*/lora)
M=$(adapter "$R"/mt/grpomt-*/lora)

score() {
  local tag=$1 module=$2
  shift 2
  python -m "src.eval.$module" "$@" --gold "$G" --out "$R/$tag.jsonl"
  python -m src.eval.evaluate --pred "$R/$tag.jsonl" --gold "$G" --out "$R/$tag.json"
}
score base gen_predictions_local --mode base_fewshot --model "$BASE"
score sft gen_predictions_local --mode student_zeroshot --model "$S"
score grpo gen_predictions_local --mode student_zeroshot --model "$A"
score mt_sft gen_predictions_mt --mode mt_sft --base-model "$BASE" --index-dir "$R/index" --lora "$S"
score mt_grpo gen_predictions_mt --mode mt_grpo --base-model "$BASE" --index-dir "$R/index" --lora "$M"
score teacher gen_predictions --mode api_fewshot
```

历史配置见 [run-log](runs/run-log.md)。复绘另需 matplotlib 和未随仓库提供的 runs/gpu-artifacts。

## 目录结构

```
src/
  data/        采集→过滤→蒸馏→grounding→切分→去污染
  reward/      reward_v1（三重门控+分层 F1+action penalty）、三元组匹配、相似度
  training/    sft_train / grpo_train / grpo_train_mt / multiturn_loop（SR 状态机移植）/ grpo_multiturn（双 mask TRL 子类）
  retrieval/   BM25 索引 + 检索服务（训练态进程内 / 部署态 FastAPI 双形态）
  serving/     在线生产落地层（Schema Repair Loop / Redis Lua 令牌桶与缓存 / FastAPI+SSE / 回归门禁）
  eval/        评测器（bootstrap CI）+ 三种预测生成（API/本地/多轮）
  schema_model.py   唯一 schema 真相源（validator 三位一体的本体）
docs/
  incidents.md          训练期事故复盘包（#008–#013）
  stage-c-trl-wiring.md 双 mask TRL 接线施工图
  trl-native-parity.md  与 TRL v0.26–v1.20.0 原生多轮对照及五项诚实口径账本
  eval-protocol.md      评测协议（冻结）
  figures/              四张图 + 生成脚本
runs/
  run-log.md            每 run 一条的实验台账
  issues-log.md         全部 13 条事故一手记录
tests/                  189 项纯 CPU 单测（含 lupa C-Lua 5.1 Lua 实测与 serving 全链路离线单测）+ 2 份 torch 多轮单测文件（19 个测试函数）
```

## 局限与诚实声明

- 天花板在数据：蒸馏 GT 含教师噪声（grounding 可疑标记率 12.5%，异构盲审外推硬错误约 2%），教师自重放仅 0.975——学生逼近的是这个含噪上界，不是任务真值。**独立复核子集（50 条，可疑优先采样）已完成**：条目级无实质错误 **94%**（异构 LLM 三层盲审交叉：机器 flag → 2×独立盲审 → 原文终裁，复核模型与教师非同家族），教师硬错误仅两个模式（占位三元组、模态外推），全部被 grounding flag 召回；全量硬错误率外推约 2%（推断值）。完整审计见 [runs/manual-shell-50-audit.md](runs/manual-shell-50-audit.md)。
- 多轮检索在本任务上信息增量 ≈ 0（benchmarks 持平）：抽取所需信息大多已在输入摘要内，检索的价值在行为协议的可训性验证，不在知识补全——这正是三格分解要回答的问题。
- 单模型（Qwen3-4B）、单任务（学术元数据）、单卡预算内的结论；跨模型尺寸与跨任务的外推未验证。

### 评测深度审计与 Sprint 0 冻结（Evaluation Deep Audit & Sprint 0 Freeze）

在生产服务层加固完成后，我们对数据分布、reward/评测器源码与多轮训练实现执行了一次源码级深度审计，实证定位了五类结构性边界（全部经源码与当前环境复现验证）：

| 审计维度 | 源码位置 | 实证发现与量化影响 |
|---|---|---|
| 目标分布稀疏 | [runs/run-log.md](runs/run-log.md) | 蒸馏全量数据 `benchmarks` 非空率仅 `26.1%`，即 `73.9%` 的样本目标为 `benchmarks: []`。 |
| 空集 reward 地板 | [src/reward/similarity.py](src/reward/similarity.py)、[src/reward/reward_v1.py](src/reward/reward_v1.py) | `match_benchmark_triples([], [])`（底层 `greedy_bipartite_f1([], [], sim_fn)`）记满分 `1.0`，而 `W_FIELD=1.0`、`W_BENCH=3.0` 使 `benchmarks` 占 `75%`（`3/4`）权重；在通过 JSON/schema 门控后、其余五字段得分为 `0` 时，仅靠预测空列表 `benchmarks: []` 即可取得 `0.75 * 0.739 = 0.554` 的退化训练 reward 地板（`evaluate.py` 的 `overall F1` 则按六字段 `1/6` 均权并取 `benchmarks_soft`）。 |
| 数值解析与刻度对齐缺陷 | [src/reward/similarity.py](src/reward/similarity.py) | `_NUM_RE` 优先匹配首个带符号数字，导致 `parse_value("Top-1: 85.3%") == -1.0`；`_aligned_pairs` 在无单位/`%` 校验下直接做 `/ 100.0` 对齐，导致 `value_hit(1.0, 100.0) is True`。 |
| 指标别名过度折叠 | [src/reward/triple_match.py](src/reward/triple_match.py) | `METRIC_ALIASES` 将 `{"rouge", "rouge1", "rouge2", "rougel", "rougescore"}` 合并为同组，导致不同评测指标被折叠为满分（`metric_similarity("ROUGE-1", "ROUGE-L") == 1.0`）。 |
| 多轮策略激励与更新口径 | [src/training/grpo_multiturn.py](src/training/grpo_multiturn.py) | `penalty_no_search=0.8` 在摘要级 BM25 信息增量近零（`benchmarks` `0.825` vs `0.823`）的前提下强制收敛到 100% 必检（`mean_searches=1.00`）；同时 `_generate_and_score_completions` 未传递 `old_per_token_logps`，`_compute_loss` 回退为 `per_token_logps.detach()`，实际为 `mu=1` 单步 on-policy REINFORCE + KL，而非带裁剪的多 epoch PPO/GRPO（详见 [docs/trl-native-parity.md](docs/trl-native-parity.md)）。 |

**Sprint 0 冻结决策（`0 CU`）**：追溯修改评测器与 reward 规则会直接破坏已有六方对照基线的同口径可比性，而继续在 `73.9%` 空目标分布上追加算力重训收益极低。因此本仓库以 **Sprint 0 冻结**收口（零新增 GPU 算力投入，保留可复现的 `189` 项纯 CPU 单测与完成 Redis Lua / CI 加固的 `src/serving/` 在线服务层）；上述五项审计发现作为第一性问题输入，直接驱动下一代非退化合取验证器（non-degenerate conjunctive verifier）与前缀单调 RLVR 训练脚手架（`prefix-rlvr-harness`）的设计。
