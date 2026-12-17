#!/usr/bin/env bash
# User-launched warm start; source policy and collected failures remain intact.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs/rsl_rl/microduck_recovery_failure
failure_batch_dir=$(mktemp -d "$PWD/logs/rsl_rl/microduck_recovery_failure/batch_XXXXXXXX")
echo "Results: $failure_batch_dir"
uv run python -u scripts/train_failure_recovery.py \
  --output "$failure_batch_dir/preflight" --num-envs 64 --updates 5 --smoke \
  2>&1 | tee "$failure_batch_dir/preflight.log"
for failure_seed in 42 43; do
  uv run python -u scripts/train_failure_recovery.py \
    --output "$failure_batch_dir/seed_$failure_seed" \
    --num-envs 2048 --updates 5000 --seed "$failure_seed" \
    --save-every 250 --eval-every 500 \
    2>&1 | tee "$failure_batch_dir/seed_$failure_seed.log"
  failure_best=$(uv run python -c 'import json,sys; p=json.load(open(sys.argv[1]))["checkpoint"]; assert p; print(p)' \
    "$failure_batch_dir/seed_$failure_seed/best_checkpoint.json")
  # This push seed is not used for training or periodic checkpoint selection.
  uv run python -u scripts/play_walk_recovery.py --headless \
    --recovery-checkpoint "$failure_best" --num-envs 100 --seed 2027 \
    --output "$failure_batch_dir/seed_$failure_seed/connection_test" \
    2>&1 | tee "$failure_batch_dir/seed_$failure_seed/connection_test.log"
done
echo "Finished: $failure_batch_dir"
