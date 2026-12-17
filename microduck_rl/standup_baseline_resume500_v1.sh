#!/usr/bin/env bash
# One baseline: original model_4999, upright_linear=1.5, 500 additional iterations.
# This block can be run as a file or pasted in full into a Bash terminal.
(
  set -u
  set -o pipefail
  microduck_baseline_project="${MICRODUCK_PROJECT_DIR:-$HOME/microduck_ws/microduck_rl}"
  if ! cd "$microduck_baseline_project"; then
    printf 'Project directory not found: %s\n' "$microduck_baseline_project" >&2
    exit 1
  fi
  if ! command -v uv >/dev/null 2>&1; then
    printf 'uv was not found in this terminal.\n' >&2
    exit 1
  fi
  microduck_baseline_source="logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt"
  if [ ! -f "$microduck_baseline_source" ]; then
    printf 'Checkpoint not found: %s/%s\n' "$PWD" "$microduck_baseline_source" >&2
    exit 1
  fi
  mkdir -p "$PWD/logs/rsl_rl/microduck_stand" || exit 1
  microduck_baseline_stamp="$(date +%Y-%m-%d_%H-%M-%S)"
  microduck_baseline_out="$(mktemp -d "$PWD/logs/rsl_rl/microduck_stand/${microduck_baseline_stamp}_upright15_resume500_XXXXXXXX")" || exit 1
  cat > "$microduck_baseline_out/train_baseline.py" <<'MICRODUCK_BASELINE_TRAIN_PY'
"""Resume the existing StandUp checkpoint for one controlled 500-update baseline.

Only the fresh directory supplied as argv[1] receives outputs. The original
checkpoint and project sources are read only. Run from the MicroDuck workspace.
"""

import hashlib
import json
import math
import os
import sys
import traceback
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


TASK = "Mjlab-StandUp-Flat-MicroDuck"
SEED, NUM_ENVS, UPDATES, ROLLOUT = 42, 4096, 500, 24


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python standup_baseline_resume500_v1.py NEW_LOG_DIR")
    project = Path.cwd().resolve()
    checkpoint = project / ("logs/rsl_rl/microduck_stand/"
                            "2026-10-17_01-54-50_microduck_stand/model_4999.pt")
    log_dir = Path(sys.argv[1]).expanduser().resolve(strict=True)
    source_dir = checkpoint.parent.resolve()
    if not log_dir.is_dir() or log_dir == source_dir or source_dir in log_dir.parents:
        raise ValueError("A separate, newly created output directory is required")
    if (log_dir / "params").exists() or any(log_dir.glob("model_*.pt")):
        raise FileExistsError("Output directory already contains training results")
    os.chdir(project)

    with (log_dir / "report.txt").open("x", encoding="utf-8") as report:
        def emit(stage, data):
            line = "BASELINE " + stage + " " + json.dumps(data, ensure_ascii=False, default=str)
            print(line, flush=True)
            report.write(line + "\n")
            report.flush()

        raw_env = env = None
        try:
            previous_warm_start = os.environ.pop("MICRODUCK_WARM_START", None)
            os.environ["MUJOCO_GL"] = "egl"
            os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"

            import torch
            from mjlab.envs import ManagerBasedRlEnv
            from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
            from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
            from mjlab.utils.os import dump_yaml
            from mjlab.utils.torch import configure_torch_backends

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; this experiment requires cuda:0")
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            configure_torch_backends()

            def require(condition, message):
                if not condition:
                    raise RuntimeError(message)

            def check_finite(states):
                checked = {}
                for label, state in states.items():
                    bad = [key for key, value in state.items()
                           if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex())
                           and not bool(torch.isfinite(value).all().item())]
                    require(not bad, f"Non-finite {label} state: {bad}")
                    checked[label] = {"entries": len(state), "all_finite": True}
                return checked

            original_sha = sha256(checkpoint)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            start_iter = int(saved["iter"])
            start_counter = int(saved["infos"]["env_state"]["common_step_counter"])
            groups = saved["optimizer_state_dict"]["param_groups"]
            require(start_iter == 4999 and start_counter == 120000,
                    "The source checkpoint iteration/counter differs from the verified checkpoint")
            require(len(groups) == 1, "Expected the verified single optimizer parameter group")
            source_lr = float(groups[0]["lr"])
            require(math.isclose(source_lr, 0.000170859375, rel_tol=1e-12, abs_tol=1e-15),
                    f"Unexpected source optimizer learning rate: {source_lr}")
            source_finite = check_finite({"actor": saved["actor_state_dict"],
                                          "critic": saved["critic_state_dict"]})
            versions = {}
            for package in ("mjlab", "rsl-rl-lib", "torch", "mujoco", "mujoco-warp"):
                try:
                    versions[package] = version(package)
                except PackageNotFoundError:
                    versions[package] = "unknown"
            source_files = ("src/mjlab_microduck/tasks/mdp.py",
                            "src/mjlab_microduck/tasks/microduck_standup_env_cfg.py",
                            "src/mjlab_microduck/tasks/__init__.py")
            emit("PLAN", {"task": TASK, "source_checkpoint": str(checkpoint),
                 "source_sha256": original_sha, "log_dir": str(log_dir),
                 "seed": SEED, "num_envs": NUM_ENVS, "additional_updates": UPDATES,
                 "steps_per_env": ROLLOUT, "upright_linear": 1.5,
                 "source_iteration": start_iter, "source_common_step_counter": start_counter,
                 "source_optimizer_lr": source_lr, "source_finite": source_finite,
                 "warm_start_removed_from_process": previous_warm_start,
                 "versions": versions, "script_sha256": sha256(__file__),
                 "source_file_sha256": {name: sha256(project / name) for name in source_files}})

            cfg = load_env_cfg(TASK, play=False)
            agent_cfg = load_rl_cfg(TASK)
            cfg.scene.num_envs = NUM_ENVS
            cfg.seed = SEED
            cfg.rewards["upright_linear"].weight = 1.5
            require(cfg.auto_reset, "Training must retain automatic episode resets")
            agent_cfg.seed = SEED
            agent_cfg.num_steps_per_env = ROLLOUT
            agent_cfg.max_iterations = UPDATES
            agent_cfg.save_interval = 250
            agent_cfg.logger = "tensorboard"
            agent_cfg.upload_model = False
            agent_cfg.experiment_name = log_dir.parent.name
            agent_cfg.run_name = log_dir.name
            agent_cfg.resume = True
            agent_cfg.load_run = checkpoint.parent.name
            agent_cfg.load_checkpoint = checkpoint.name
            if isinstance(agent_cfg.algorithm, dict):
                agent_cfg.algorithm["learning_rate"] = source_lr
            else:
                agent_cfg.algorithm.learning_rate = source_lr

            raw_env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
            env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
            agent_dict, env_dict = asdict(agent_cfg), asdict(cfg)
            (log_dir / "params").mkdir()
            dump_yaml(log_dir / "params" / "agent.yaml", agent_dict)
            dump_yaml(log_dir / "params" / "env.yaml", env_dict)
            runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
            runner = runner_cls(env, agent_dict, str(log_dir), device="cuda:0")
            runner.load(str(checkpoint), strict=True, map_location="cuda:0")
            require(int(runner.current_learning_iteration) == start_iter,
                    "Checkpoint iteration was not restored; do not start learning")
            require(int(raw_env.common_step_counter) == start_counter,
                    "Checkpoint curriculum counter was not restored; do not start learning")
            loaded_lrs = [float(group["lr"]) for group in runner.alg.optimizer.param_groups]
            require(len(loaded_lrs) == 1 and math.isclose(loaded_lrs[0], source_lr, rel_tol=1e-12),
                    "Loaded optimizer learning rate differs from the checkpoint")
            require(math.isclose(float(runner.alg.learning_rate), source_lr, rel_tol=1e-12),
                    "Algorithm and optimizer learning rates must agree before learning")
            loaded_finite = check_finite({"actor": runner.alg.actor.state_dict(),
                                          "critic": runner.alg.critic.state_dict()})

            # reset() applies curricula at the restored counter before sampling poses.
            # It does not perform a simulation step or reset common_step_counter.
            env.reset()
            require(int(raw_env.common_step_counter) == start_counter,
                    "Reset unexpectedly changed the curriculum counter")
            require(int(runner.current_learning_iteration) == start_iter,
                    "Reset unexpectedly changed the learning iteration")
            upright = float(raw_env.reward_manager.get_term_cfg("upright_linear").weight)
            require(math.isclose(upright, 1.5, abs_tol=1e-12), "Baseline reward weight is not 1.5")
            pose_params = raw_env.event_manager.get_term_cfg("set_ground_state").params
            expected_mix = {"standing_prob": .15, "sitting_prob": .20,
                            "face_down_prob": .30, "face_up_prob": .35}
            actual_mix = {key: float(pose_params[key]) for key in expected_mix}
            require(all(math.isclose(actual_mix[key], value, abs_tol=1e-12)
                        for key, value in expected_mix.items()), "Final-stage pose mixture was not applied")
            weights = {name: float(raw_env.reward_manager.get_term_cfg(name).weight)
                       for name, term in cfg.rewards.items() if term is not None}
            emit("READY", {"runner": runner_cls.__module__ + "." + runner_cls.__qualname__,
                 "iteration": start_iter, "common_step_counter": start_counter,
                 "optimizer_lrs": loaded_lrs, "algorithm_lr": float(runner.alg.learning_rate),
                 "ground_state_mix": actual_mix, "reward_weights": weights,
                 "loaded_finite": loaded_finite,
                 "note": "Training resumes normalization updates; no inference evaluation is run"})
            del saved

            runner.learn(num_learning_iterations=UPDATES, init_at_random_ep_len=True)

            expected_iter = start_iter + UPDATES - 1
            expected_counter = start_counter + UPDATES * ROLLOUT
            require(int(runner.current_learning_iteration) == expected_iter,
                    "Completed learning iteration differs from the requested 500 updates")
            require(int(raw_env.common_step_counter) == expected_counter,
                    "Completed environment-step counter differs from the requested rollout count")
            final_path = log_dir / f"model_{expected_iter}.pt"
            require(final_path.is_file(), f"Final checkpoint is missing: {final_path}")
            final = torch.load(final_path, map_location="cpu", weights_only=False)
            require(int(final["iter"]) == expected_iter, "Saved checkpoint iteration mismatch")
            require(int(final["infos"]["env_state"]["common_step_counter"]) == expected_counter,
                    "Saved checkpoint curriculum counter mismatch")
            final_finite = check_finite({"actor": final["actor_state_dict"],
                                         "critic": final["critic_state_dict"]})
            require(sha256(checkpoint) == original_sha, "Original checkpoint hash changed")
            emit("COMPLETE", {"additional_updates": UPDATES, "final_checkpoint": str(final_path),
                 "final_iteration": expected_iter, "final_common_step_counter": expected_counter,
                 "final_optimizer_lrs": [float(group["lr"]) for group in
                                         final["optimizer_state_dict"]["param_groups"]],
                 "final_algorithm_lr": float(runner.alg.learning_rate),
                 "final_finite": final_finite, "original_checkpoint_unchanged": True,
                 "report": str(log_dir / "report.txt")})
        except BaseException as exc:
            emit("ERROR", {"type": type(exc).__name__, "message": str(exc),
                            "traceback": traceback.format_exc()})
            raise
        finally:
            active_error = sys.exc_info()[0] is not None
            try:
                if env is not None:
                    env.close()
                elif raw_env is not None:
                    raw_env.close()
            except BaseException as exc:
                emit("CLOSE_ERROR", {"type": type(exc).__name__, "message": str(exc)})
                if not active_error:
                    raise


if __name__ == "__main__":
    main()

MICRODUCK_BASELINE_TRAIN_PY
  printf 'Starting baseline: upright_linear=1.5, 500 additional iterations.\n'
  printf 'Source checkpoint: %s/%s\n' "$PWD" "$microduck_baseline_source"
  printf 'New run directory: %s\n' "$microduck_baseline_out"
  printf 'Full training log: %s/train.log\n' "$microduck_baseline_out"
  env -u MICRODUCK_WARM_START PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    uv run --no-sync python -u "$microduck_baseline_out/train_baseline.py" "$microduck_baseline_out" 2>&1 \
    | tee "$microduck_baseline_out/train.log" \
    | awk '
        /^BASELINE / { print; fflush(); next }
        /Learning iteration/ {
          progress_count++
          if (progress_count == 1 || progress_count % 25 == 0) { print; fflush() }
          next
        }
        /Traceback|RuntimeError|ValueError|AssertionError|FileNotFoundError|ModuleNotFoundError/ { print; fflush() }
      '
  microduck_baseline_statuses=("${PIPESTATUS[@]}")
  microduck_baseline_status=0
  for microduck_baseline_one_status in "${microduck_baseline_statuses[@]}"; do
    if [ "$microduck_baseline_one_status" -ne 0 ]; then
      microduck_baseline_status="$microduck_baseline_one_status"
      break
    fi
  done
  printf 'Exit code: %s\n' "$microduck_baseline_status"
  if [ "$microduck_baseline_status" -ne 0 ]; then
    printf '\nTRAIN_LOG_TAIL\n' >> "$microduck_baseline_out/report.txt"
    tail -n 30 "$microduck_baseline_out/train.log" >> "$microduck_baseline_out/report.txt"
    tail -n 20 "$microduck_baseline_out/train.log"
  fi
  printf 'Attach this file: %s/report.txt\n' "$microduck_baseline_out"
  exit "$microduck_baseline_status"
)
