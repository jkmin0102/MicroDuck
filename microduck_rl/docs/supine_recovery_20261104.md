# Supine recovery while retaining prone recovery

The user visually confirmed prone recovery of
`logs/rsl_rl/microduck_recovery_discovery/batch_iKu7euGb/seed_43/model_4999.pt`.
Its standard evaluation scored standing 100%, sitting 98%, prone 100%, and
supine-family 0%. The historical supine-family distribution includes rotations
up to +/-90 degrees from flat supine; it is not a flat-back-only evaluation.

## Measured starting frontier

No retraining was used for this diagnostic. With 64 environments per angle,
10 seconds, zero commands, and no external pushes, the source checkpoint scored:

| Absolute long-axis roll from flat supine | Held-upright success |
|---|---:|
| 0 degrees (flat back) | 0/64 |
| 90 degrees (side) | 0/64 |
| 120 degrees | 0/64 |
| 150 degrees (near prone) | 62/64 |

Outputs are `logs/recovery_diagnostics/supine_bridge_seed43_angle*_20261104/`.
Angles are rotations about the body's long axis while lying down, not trunk
tilt from vertical. At 180 degrees the start is prone. The previous prone
recovery success supplies a useful end of this bridge.

## Prepared experiment

Task: `Mjlab-RecoverySupine-Flat-MicroDuck`. Start from the verified source
weights/normalizers/optimizer and restart update counters. Rewards, actuator
physics, observation contract, and physics randomization match RecoveryDiscovery.
Only the reset distribution and its evaluation-driven progression change.

Reset mixture: 30% prone, 10% sitting, 10% standing, 50% supine bridge. Within
the last bucket, 20% are exactly flat on the back (10% of all environments),
and the remainder sample both roll directions between the current minimum and
180 degrees. The minimum decreases through 150, 135, ..., 15, 0 degrees.

Before learning, evaluate the source. Every 500 subsequent updates evaluate:

1. The original four-pose battery, preserving historical comparability.
2. Exactly flat on the back, separately from the mixed supine-family score.
3. Both signs of the current minimum roll angle (the difficult edge).

Use 100 trials per pose, evaluation seed 42, zero commands, 10 seconds, and
height >= .10 m / tilt <=20 degrees for a continuous second. Promotion requires
**final held success** >=80% at the current edge, plus prone >=95%, standing
>=95%, and sitting >=90%. Otherwise retain the current difficulty. A successful
baseline can skip the already-mastered initial edge before training begins.
Live event-manager parameters change only for future resets; existing episodes
are not teleported or forced along a motion trajectory.

If the retention thresholds fail twice consecutively, stop with `stopped.json`
and preserve the last eligible candidate in `best_checkpoint.json`. Eligible
candidates are ranked on fixed distributions (flat supine, original supine
family, prone, sitting, standing), never on a changing edge. This is a practical
regression check, not a statistical guarantee that skills cannot be forgotten.
Original checkpoint files are never overwritten.

## Launch in tmux

```bash
cd /home/fcsl/microduck_ws/microduck_rl
bash scripts/run_supine_recovery.sh
```

This user-launched batch first runs a 64-environment, five-update warm-start
preflight, including the 100-trial evaluation/retention path and ONNX export.
Then seeds 42 and 43 independently warm-start from the same verified model and
each run up to 5000 updates at 4096 environments. Saves occur every 250 updates;
evaluation every 500. There is no video recording or time limit. An error or
retention stop ends the batch (including before the second seed, if applicable).

Outputs: `logs/rsl_rl/microduck_recovery_supine/batch_*/seed_*/`:

- `evaluation_summary.csv`: original four-pose results.
- `supine_progress.jsonl`: flat-back and edge results, retained skills, advancement.
- `curriculum_state.json`: current difficulty and best candidate.
- `model_*.curriculum.json`: checkpoint-specific state for `--resume`.
- `best_checkpoint.json`: eligible candidate; may remain the original model.
- `complete.json` or `stopped.json`: normal completion or retention stop.

For resumption into a **new** output directory, use the generic launcher with
`--task Mjlab-RecoverySupine-Flat-MicroDuck --checkpoint <checkpoint> --resume`
and positive `--eval-every`; the corresponding curriculum sidecar is required.

To view a candidate from exactly flat supine:

```bash
uv run python scripts/play_recovery_pose.py \
  --checkpoint PATH_TO_CANDIDATE --pose face_up --face-up-roll-deg 0
```

## Checks performed before handing off

Fourteen CPU tests passed for roll geometry, mixture preservation, task isolation,
retention thresholds, stage progression, checkpoint scheduling, and resume state.
The shell and Python syntax and CLI help passed. A 64-environment, 100-step GPU
**inference-only** check loaded the existing policy, applied a live 135-degree
reset bound, confirmed the actual orientations, and produced finite 61D-to-14D
actions without termination. No new training was launched; the runtime training
and export preflight is performed when the user runs the batch command.
