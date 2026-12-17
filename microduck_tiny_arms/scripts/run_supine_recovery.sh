#!/usr/bin/env bash
# Warm-start both seeds from the user-verified prone recovery checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
supine_source=${1:-logs/rsl_rl/microduck_recovery_discovery/batch_iKu7euGb/seed_43/model_4999.pt}
test -f "$supine_source"
mkdir -p logs/rsl_rl/microduck_recovery_supine
supine_batch_dir=$(mktemp -d "$PWD/logs/rsl_rl/microduck_recovery_supine/batch_XXXXXXXX")
echo "Source: $supine_source"
echo "Results: $supine_batch_dir"

# Run the required runtime/training/export check only when the user launches.
uv run python -u scripts/train_recovery_discovery.py \
  --task Mjlab-RecoverySupine-Flat-MicroDuck \
  --checkpoint "$supine_source" --output "$supine_batch_dir/preflight" \
  --num-envs 64 --updates 5 --seed 42 --eval-every 5 --eval-envs 100 \
  2>&1 | tee "$supine_batch_dir/preflight.log"

for supine_seed in 42 43; do
  uv run python -u scripts/train_recovery_discovery.py \
    --task Mjlab-RecoverySupine-Flat-MicroDuck \
    --checkpoint "$supine_source" --output "$supine_batch_dir/seed_$supine_seed" \
    --num-envs 4096 --updates 5000 --seed "$supine_seed" \
    --save-every 250 --eval-every 500 --eval-envs 100 --eval-seed 42 \
    2>&1 | tee "$supine_batch_dir/seed_$supine_seed.log"
done
echo "Finished: $supine_batch_dir"
