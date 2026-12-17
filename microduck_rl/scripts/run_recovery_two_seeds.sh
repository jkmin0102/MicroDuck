#!/usr/bin/env bash
# User-launched batch: scratch preflight, then two independent training runs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mkdir -p logs/rsl_rl/microduck_recovery_discovery
recovery_batch_dir=$(mktemp -d "$PWD/logs/rsl_rl/microduck_recovery_discovery/batch_XXXXXXXX")
echo "Results: $recovery_batch_dir"

# Mandatory short check before long runs; also exercises the evaluation path.
uv run python -u scripts/train_recovery_discovery.py \
  --from-scratch --output "$recovery_batch_dir/preflight" \
  --num-envs 64 --updates 5 --seed 42 \
  --eval-every 5 --eval-envs 4 \
  2>&1 | tee "$recovery_batch_dir/preflight.log"

for recovery_seed in 42 43; do
  uv run python -u scripts/train_recovery_discovery.py \
    --from-scratch --output "$recovery_batch_dir/seed_$recovery_seed" \
    --num-envs 4096 --updates 5000 --seed "$recovery_seed" \
    --save-every 250 --eval-every 1000 --eval-envs 100 --eval-seed 42 \
    2>&1 | tee "$recovery_batch_dir/seed_$recovery_seed.log"
done

echo "Finished. Evaluation summaries: $recovery_batch_dir/seed_*/evaluation_summary.csv"
