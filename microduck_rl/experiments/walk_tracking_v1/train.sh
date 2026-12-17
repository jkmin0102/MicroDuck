#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$TASK_ROOT"
RUN_DIR="logs/train_$(date +%Y%m%d_%H%M%S)"
mkdir -p logs
printf 'Training output: %s/%s\n' "$TASK_ROOT" "$RUN_DIR"
./run.sh scripts/train_walk_tracking.py --output "$RUN_DIR" --num-envs 2048 --updates 4000 --seed 42 "$@" 2>&1 | tee "${RUN_DIR}.log"
