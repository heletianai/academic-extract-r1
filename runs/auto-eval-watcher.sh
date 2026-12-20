#!/bin/bash
# 训练跑完自动触发评测（移除自动关机副作用，避免跳过评测或异常时误关机）。
# 用法：RUN_DIR=/path/to/run bash runs/auto-eval-watcher.sh
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG="${LOG:-$REPO_DIR/runs/auto-eval-watcher.log}"
RUN_DIR="${RUN_DIR:-$REPO_DIR/outputs/grpo_mt/grpomt-20260722-170547}"
exec >> "$LOG" 2>&1
echo "[watcher] started $(date '+%F %T')"

while pgrep -f grpo_train_mt.py > /dev/null; do sleep 60; done
echo "[watcher] train process gone $(date '+%F %T')"
sleep 30

if [ -d "$RUN_DIR/lora" ]; then
  echo "[watcher] lora found -> eval pipeline"
  timeout 7200 bash "$REPO_DIR/runs/eval-mt-pipeline.sh"
  echo "[watcher] eval exit=$? $(date '+%F %T')"
else
  echo "[watcher] NO lora (train crashed?) -> skip eval, keep scene"
fi

echo "[watcher] done $(date '+%F %T') (auto-shutdown disabled; stop instance manually if needed)"
