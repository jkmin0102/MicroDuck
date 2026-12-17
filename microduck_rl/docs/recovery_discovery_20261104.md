# Recovery diagnosis and discovery experiment — 2026-11-04

The local VelStand policy walks forward, but the user observed that it remains
fallen after a single push, including with all velocity commands set to zero.
Repeated pushes and automatic episode resets were removed for this observation.
The measurements below concern the **StandUp expert**, not a measured VelStand
success rate. No policy has been deployed to the robot by this experiment.

## Baseline measurement

Source: `logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt`.
Task: `Mjlab-StandUp-Flat-MicroDuck`; seed 42; 100 environments per pose;
10 seconds; all 13 command components zero; no pushes or automatic resets.
Physics/reward curricula are evaluated at counter 120000. Observation noise and
domain randomization remain enabled; the actor normalizer is frozen.
Success means height >= 0.10 m and tilt <= 20 degrees for one continuous second.

| Start | Success | Final height | Final tilt | Final joint speed RMS |
|---|---:|---:|---:|---:|
| Standing | 100/100 | 0.11575 m | 0.81 deg | 0.0122 rad/s |
| Sitting | 100/100 | 0.11577 m | 0.83 deg | 0.0110 rad/s |
| Face down | 0/100 | 0.11507 m | 34.80 deg | 0.00070 rad/s |
| Face up | 0/100 | 0.05938 m | 62.94 deg | 0.00110 rad/s |

Outputs: `logs/recovery_diagnostics/original_zero_20261104_c/`.
The earlier `_20261104` and `_b` directories are incomplete diagnostic attempts,
not completed batteries; use the directory containing `manifest.json`.

Final two-second weighted reward rates total 11.13 for standing, 7.83 for the
face-down failure, and 4.02 for the face-up failure. In particular,
`body_pose_tracking` still pays 2.64 and 1.31 in those failures. Positive reward
alone does not prove a local optimum, but these poses retain substantial reward
without achieving the stand criterion.

A nominal CPU geometry replay of the saved final states finds jaw + both feet
near the floor for all face-down trials; face-up additionally has trunk contact.
Both failures put `neck_pitch` within the outer 5% of its joint range in 100/100
trials. Successful standing/sitting trials have only the feet near the floor
and no joint in this limit band. This probe checks geometric contact within
1 mm, not actual load-bearing force or BAM dynamics.

## Isolated discovery stage

New task: `Mjlab-RecoveryDiscovery-Flat-MicroDuck`.
Existing StandUp and VelStand task definitions are preserved.

- Use the StandUp physics, BAM actuators, 61D actor observations, sensor noise,
  NaN termination, and final source-policy center-of-mass randomization ranges.
- Use 10-second episodes, no external pushes, and a fixed 15% standing / 20%
  sitting / 30% face-down / 35% face-up reset mixture.
- Keep the discovery-stage standing rewards; disable body-pose tracking and
  late arrival/torque/head-bias polish. Use action-rate weight -0.1 and body
  angular-velocity weight -0.025.
- Keep head/body commands small and sample exact zero 90% of the time. All
  observation slots remain present and have some nonzero training samples.
- Do not automatically strengthen penalties or introduce body-pose control
  merely because an iteration threshold was reached. Evaluate recovery first.

This is a multi-change exploratory experiment, not a causal ablation proving
which term caused the original failure. Reverse-curriculum starts and explicit
head-support/neck-limit reward changes are not implemented in this first trial.

## Validation and commands

The 64-environment, 5-update warm-start smoke run passed. It checked restored
optimizer learning rate, reset iteration/curriculum counters, finite actor and
critic parameters, 61D observations, checkpoint saving, and normalizer-inclusive
ONNX export with finite `[1,61] -> [1,14]` inference. The source checkpoint hash
was unchanged. Fourteen configuration/NaN regression tests passed.

```bash
uv run python scripts/train_recovery_discovery.py \
  --checkpoint logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt \
  --output logs/rsl_rl/microduck_recovery_discovery/NEW_RUN \
  --num-envs 4096 --updates 250

uv run python scripts/diagnose_recovery.py \
  --checkpoint PATH_TO_CHECKPOINT \
  --output logs/recovery_diagnostics/NEW_EVALUATION

uv run python scripts/probe_recovery_geometry.py \
  logs/recovery_diagnostics/NEW_EVALUATION
```

The launcher refuses an existing output directory, logs locally to TensorBoard,
and does not upload. By default it warm-starts weights, normalizers and optimizer
but restarts iteration counters; `--resume` instead preserves saved counters.
The diagnostic defaults to the original StandUp task and counter 120000 so
before/after policies face the same evaluation setup, irrespective of their
training counters. It saves trajectories, initial/final states, rewards, and
checkpoint provenance. Evaluation success is not a deployment qualification.

## 250-update pilot result

Run: `logs/rsl_rl/microduck_recovery_discovery/20261104_pilot250/`.
Warm-started from the same original StandUp checkpoint at seed 42, 4096 envs,
24 steps per update; completed 250 updates (24,576,000 transitions), checkpoint
`model_249.pt`. All 250 logs reported zero NaN terminations and no audited
penalty had a positive sign. Final ONNX export and finite inference passed.
The original checkpoint hash is unchanged.

Evaluation: `logs/recovery_diagnostics/discovery250_zero_20261104/`.
Initial qpos and qvel arrays match the baseline **exactly** for every pose.
This comparison does not assert bit-exact matching of every hidden physics or
sensor-randomization buffer; see the saved manifests and `comparison.json`.

| Start | Before success | After success | After final height | After final tilt |
|---|---:|---:|---:|---:|
| Standing | 100/100 | 100/100 | 0.11618 m | 1.19 deg |
| Sitting | 100/100 | 98/100 | 0.11552 m | 2.35 deg |
| Face down | 0/100 | 0/100 | 0.11072 m | 29.66 deg |
| Face up | 0/100 | 0/100 | 0.06265 m | 66.19 deg |

Both failed pose families still show jaw + foot proximity to the floor and
`neck_pitch` near a limit in 100/100 trials. Standing final joint-speed RMS
increased from 0.012 to 0.264 rad/s in this batch, another reason not to promote
this candidate based on a slightly smaller face-down tilt.

**Recovery has not been achieved.** This bounded pilot is not evidence that
longer training could never help, nor a causal diagnosis of an individual
reward term. It does show that this 250-update intervention did not escape the
failure poses. The candidate is retained for analysis, not promoted to VelStand.

The next experimental design should target the observed jaw-supported,
neck-limit posture: inspect reward tradeoffs for leaving that posture and
introduce physically checked easier recovery starts before expanding to full
prone/supine starts. Contact penalties must not prohibit transient head support
needed to rise; any neck-limit penalty must use the observed joint position.
Retain sitting/standing trials as regression checks, and require recovery
success before introducing smoothing/body-command polish or training VelStand.

## User-launched unattended scratch batch

Run from tmux when ready:

```bash
cd /home/fcsl/microduck_ws/microduck_rl
bash scripts/run_recovery_two_seeds.sh
```

This command was prepared without launching training. It creates a unique
`batch_*` folder under `logs/rsl_rl/microduck_recovery_discovery/`, runs a
64-environment/5-update scratch preflight (including a 4-environment-per-pose
evaluation), then trains seeds 42 and 43 sequentially from scratch, each with
4096 environments and 5000 updates. No video recording or time limit is used.

Each run saves every 250 completed updates and evaluates every 1000, with 100
trials per pose, zero commands, no pushes, and fixed evaluation seed 42.
`model_999.pt` corresponds to 1000 completed updates; `model_4999.pt` is the final
checkpoint. Training pauses during evaluation while its optimizer, buffers and
RNG remain in the parent process; evaluation runs in a separate process.
Results accumulate in each seed's `evaluation_summary.csv` and `evaluations/`.
The batch exits on an error, with output retained in its per-run log files.

The scheduler's exact update boundaries, resume numbering and final-save
deduplication passed three CPU-only mock tests. Shell syntax and CLI help were
checked without running a training environment. The scratch runtime preflight
is intentionally deferred to the user's invocation of the batch command.

## Completed scratch batch: `batch_iKu7euGb`

The user ran the batch. Both seeds completed all 5000 updates, five scheduled
evaluations, 20 saved checkpoints, and final ONNX export. Final weights are
finite, all logged NaN terminations are zero, and each final evaluation's SHA256
matches the actual checkpoint. No training process remained at review time.

Final automatic evaluation (100 trials per pose, evaluation seed 42, same
10-second zero-command protocol and one-second held-upright criterion):

| Start | Seed 42 @ 5000 | Seed 43 @ 5000 |
|---|---:|---:|
| Standing | 100/100 | 100/100 |
| Sitting | 96/100 | 98/100 |
| Face down | 100/100 | 100/100 |
| Face up | 0/100 | 0/100 |

All final reported successes also satisfy the final held-upright criterion;
the final qpos arrays independently confirm the height/tilt classification.
Mean face-down first held-success time is 1.229 / 1.231 seconds, including the
required one-second hold. These metrics do not establish motion quality or
real-robot safety; no new video was recorded or visually reviewed.

Face-down acquisition happened between the 1000- and 2000-update evaluations:
seed 42 improved 0 -> 100%, seed 43 improved 0 -> 99%. From 3000 onward both
scored 100%. Face-up recovery stayed at 0% in every scheduled evaluation for
both seeds. Thus the earlier 250-update warm-start pilot failure did not predict
the outcome of this longer, from-scratch experiment.

First candidate for manual inspection:
`logs/rsl_rl/microduck_recovery_discovery/batch_iKu7euGb/seed_43/model_4999.pt`.
It matches the best observed sitting score (98%) while retaining 100% standing
and face-down recovery; the two-trial sitting difference from seed 42 is not
proof of general superiority. Results are in each seed's `evaluation_summary.csv`.

The remaining target is face-up recovery while preserving acquired face-down
recovery. Walking/push/recovery integration was not evaluated or updated by
this batch; the existing VelStand checkpoint remains a different policy.
