"""Controlled MicroDuck continuation: change only the reset-pose mixture.

Run from the existing microduck_rl workspace:
    uv run python -u train_fd60.py NEW_RUN_DIRECTORY
    uv run python -u train_fd60.py --evaluate COMPLETED_RUN_DIRECTORY

This uses the user's previously verified training API and reports. It does not
edit project sources or overwrite existing checkpoints. Trust the original
checkpoint before using torch.load(weights_only=False).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import shutil
import subprocess
import tempfile
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

TASK = "Mjlab-StandUp-Flat-MicroDuck"
SEED, NUM_ENVS, UPDATES, ROLLOUT = 42, 4096, 500, 24
MIX = {"standing_prob": 0.10, "sitting_prob": 0.20,
       "face_down_prob": 0.60, "face_up_prob": 0.10}
BASE = Path("logs/standup_compare/2026-10-26_14-28-43_three_models_100x3_8L4vId37")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same_numbers(actual, expected):
    return set(actual) == set(expected) and all(
        math.isclose(float(actual[k]), float(expected[k]), rel_tol=1e-12, abs_tol=1e-12)
        for k in expected
    )


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main():
    require(len(sys.argv) == 2, "Usage: train_fd60.py NEW_RUN_DIRECTORY")
    project = Path.cwd().resolve()
    out = Path(sys.argv[1]).expanduser().resolve(strict=True)
    require(out.is_dir(), "Output directory is missing")
    require(not any(out.glob("model_*.pt")) and not (out / "params").exists()
            and not (out / "experiment.json").exists(), "Use a fresh output directory")
    manifest_path = project / BASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["checkpoints"]["original"]
    checkpoint = Path(source["path"]).resolve(strict=True)
    # Protect every existing model directory listed in the evaluation manifest.
    for item in manifest["checkpoints"].values():
        protected = Path(item["path"]).resolve().parent
        require(out != protected and protected not in out.parents,
                "Output directory cannot be inside an existing checkpoint directory")
    protected_files = {project / name: digest
                       for name, digest in manifest["source_file_sha256"].items()}
    protected_files[checkpoint] = source["sha256"]
    for item in manifest["training_reports"].values():
        protected_files[Path(item["path"])] = item["sha256"]
    def verify_files():
        for path, expected in protected_files.items():
            require(path.is_file() and sha256(path) == expected,
                    f"Recorded file changed or missing: {path}")
    verify_files()
    for package, expected in manifest["versions"].items():
        require(version(package) == expected, f"Package version changed: {package}")
    report_path = Path(manifest["training_reports"]["baseline15"]["path"])
    records = {}
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("BASELINE "):
            _, stage, payload = line.split(" ", 2)
            require(stage not in records, f"Duplicate baseline report stage: {stage}")
            records[stage] = json.loads(payload)
    require({"PLAN", "READY", "COMPLETE"} <= records.keys(), "Incomplete baseline report")
    require(not ({"ERROR", "CLOSE_ERROR"} & records.keys()), "Baseline report contains an error")
    baseline = records["READY"]
    plan = records["PLAN"]
    require(plan["source_sha256"] == source["sha256"] and plan["task"] == TASK
            and plan["num_envs"] == NUM_ENVS and plan["steps_per_env"] == ROLLOUT
            and plan["additional_updates"] == UPDATES and plan["seed"] == SEED,
            "Baseline experiment settings differ")

    # Set process-only flags BEFORE importing MuJoCo / task plugins.
    os.environ.pop("MICRODUCK_WARM_START", None)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    import torch
    import mjlab.tasks  # Registers installed task plugins.
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.os import dump_yaml
    from mjlab.utils.torch import configure_torch_backends
    require(torch.cuda.is_available(), "CUDA is unavailable")
    configure_torch_backends()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    start = int(saved["iter"])
    counter = int(saved["infos"]["env_state"]["common_step_counter"])
    require((start, counter) == (4999, 120000), "Unexpected Original checkpoint counters")
    groups = saved["optimizer_state_dict"]["param_groups"]
    require(len(groups) == 1, "Expected a single optimizer parameter group")
    lr = float(groups[0]["lr"])
    require(math.isfinite(lr) and lr > 0 and
            math.isclose(lr, float(baseline["algorithm_lr"]), rel_tol=1e-12),
            "Starting learning rate differs from the baseline")
    def finite_models(data):
        for name in ("actor_state_dict", "critic_state_dict"):
            require(name in data, f"Missing model state: {name}")
            for key, value in data[name].items():
                if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
                    require(bool(torch.isfinite(value).all()), f"Non-finite tensor: {name}/{key}")
    finite_models(saved)
    cfg, agent = load_env_cfg(TASK, play=False), load_rl_cfg(TASK)
    cfg.seed = agent.seed = SEED
    cfg.scene.num_envs = NUM_ENVS
    require(cfg.auto_reset, "Training requires automatic episode resets")
    require(math.isclose(cfg.rewards["body_ang_vel"].weight, -0.05, abs_tol=1e-12),
            "body_ang_vel must remain at the original -0.05")
    require(math.isclose(cfg.rewards["upright_linear"].weight, 1.5, abs_tol=1e-12),
            "upright_linear must remain at 1.5")
    mix_term = cfg.curriculum["ground_state_mix"]
    require(mix_term.params["event_name"] == "set_ground_state"
            and mix_term.func.__name__ == "event_param_curriculum",
            "Unexpected ground_state_mix curriculum implementation")
    original_stages = deepcopy(mix_term.params["param_stages"])
    # Keep the curriculum term but give it ONE constant stage for this run.
    # The event defaults must also match before the first reset.
    mix_term.params["param_stages"] = [{"step": 0, "params": dict(MIX)}]
    cfg.events["set_ground_state"].params.update(MIX)
    agent.num_steps_per_env, agent.max_iterations, agent.save_interval = ROLLOUT, UPDATES, 250
    agent.logger, agent.upload_model = "tensorboard", False
    agent.experiment_name, agent.run_name = "microduck_stand", out.name
    agent.resume, agent.load_run, agent.load_checkpoint = True, checkpoint.parent.name, checkpoint.name
    if isinstance(agent.algorithm, dict):
        agent.algorithm["learning_rate"] = lr
    else:
        agent.algorithm.learning_rate = lr
    # Explicitly preserve checkpoint LR instead of accidentally restarting at the default.
    (out / "params").mkdir()
    dump_yaml(out / "params" / "env.yaml", asdict(cfg))
    agent_dict = asdict(agent)
    dump_yaml(out / "params" / "agent.yaml", agent_dict)
    write_json(out / "experiment.json", {
        "task": TASK, "source_checkpoint": str(checkpoint), "source_sha256": source["sha256"],
        "seed": SEED, "num_envs": NUM_ENVS, "additional_updates": UPDATES,
        "steps_per_env": ROLLOUT, "reset_pose_probabilities": MIX,
        "original_mixture_stages": original_stages, "source_iteration": start,
        "source_common_step_counter": counter, "initial_learning_rate": lr,
        "reference_baseline_report": str(report_path), "versions": manifest["versions"],
        "source_file_sha256": manifest["source_file_sha256"],
        "launcher_sha256": sha256(__file__),
    })
    raw = env = None
    try:
        raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        require(runner_cls.__module__ + "." + runner_cls.__qualname__ == baseline["runner"],
                "Runner class differs from the verified baseline")
        runner = runner_cls(env, agent_dict, str(out), device="cuda:0")
        runner.load(str(checkpoint), strict=True, map_location="cuda:0")
        require(int(runner.current_learning_iteration) == start
                and int(raw.common_step_counter) == counter, "Resume counters were not restored")
        loaded_lrs = [float(g["lr"]) for g in runner.alg.optimizer.param_groups]
        require(len(loaded_lrs) == 1 and math.isclose(loaded_lrs[0], lr, rel_tol=1e-12)
                and math.isclose(float(runner.alg.learning_rate), lr, rel_tol=1e-12),
                "Optimizer / PPO learning rates were not restored consistently")
        env.reset()  # Apply the other existing curricula at the restored counter.
        require(int(raw.common_step_counter) == counter, "reset() unexpectedly changed the counter")
        def verify_live_settings():
            params = raw.event_manager.get_term_cfg("set_ground_state").params
            actual = {k: float(params[k]) for k in MIX}
            require(same_numbers(actual, MIX), f"Pose mixture was overwritten: {actual}")
            weights = {k: float(raw.reward_manager.get_term_cfg(k).weight)
                       for k, term in cfg.rewards.items() if term is not None}
            require(same_numbers(weights, baseline["reward_weights"]),
                    "A live reward weight differs from Baseline 1.5")
            return actual, weights
        actual, weights = verify_live_settings()
        ready = {"checkpoint": str(checkpoint), "iteration": start,
                 "common_step_counter": counter, "pose_mix": actual,
                 "body_ang_vel": weights["body_ang_vel"], "upright_linear": weights["upright_linear"],
                 "optimizer_lr": loaded_lrs[0], "additional_updates": UPDATES, "output": str(out)}
        write_json(out / "ready.json", ready)
        print("FD60 READY " + json.dumps(ready), flush=True)
        del saved
        runner.learn(num_learning_iterations=UPDATES, init_at_random_ep_len=True)
        verify_live_settings()
        expected_iter, expected_counter = start + UPDATES - 1, counter + UPDATES * ROLLOUT
        require(int(runner.current_learning_iteration) == expected_iter
                and int(raw.common_step_counter) == expected_counter, "Unexpected final counters")
        final_path = out / f"model_{expected_iter}.pt"
        require(final_path.is_file(), "Final checkpoint is missing")
        final = torch.load(final_path, map_location="cpu", weights_only=False)
        require(int(final["iter"]) == expected_iter and
                int(final["infos"]["env_state"]["common_step_counter"]) == expected_counter,
                "Final checkpoint counters differ from the live runner")
        finite_models(final)
        verify_files()
        complete = {"final_checkpoint": str(final_path), "sha256": sha256(final_path),
                    "iteration": expected_iter, "common_step_counter": expected_counter,
                    "additional_updates": UPDATES, "pose_mix": MIX,
                    "finite_actor_and_critic": True, "protected_files_unchanged": True}
    finally:
        if env is not None:
            env.close()
        elif raw is not None:
            raw.close()
    write_json(out / "complete.json", complete)
    print("FD60 COMPLETE " + json.dumps(complete), flush=True)


def evaluate(run_directory):
    """Use the verified evaluator; report actual identity, not the worker alias."""
    project = Path.cwd().resolve()
    run = Path(run_directory).expanduser().resolve(strict=True)
    done = json.loads((run / "complete.json").read_text(encoding="utf-8"))
    checkpoint = Path(done["final_checkpoint"]).resolve(strict=True)
    require(checkpoint.parent == run, "Final checkpoint is not in the selected run")
    require(sha256(checkpoint) == done["sha256"], "New checkpoint has changed")
    base = project / BASE
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    evaluator = base / "eval_compare.py"
    require(sha256(evaluator) == manifest["script_sha256"], "Original evaluator has changed")
    for name, digest in manifest["source_file_sha256"].items():
        require(sha256(project / name) == digest, f"Source changed: {name}")
    for package, expected in manifest["versions"].items():
        require(version(package) == expected, f"Package version changed: {package}")
    out = Path(tempfile.mkdtemp(prefix="fd60_eval_", dir=str(project / "logs/standup_compare")))
    shutil.copy2(evaluator, out / "eval_compare.py")
    # Original is a reference-worker SLOT in the existing evaluator. It is not
    # the model identity. Preserve that distinction explicitly in all metadata.
    write_json(out / "reference_manifest.json", manifest)
    cfg = deepcopy(manifest)
    cfg["checkpoints"]["original"] = {
        "path": str(checkpoint), "sha256": done["sha256"], "iteration": done["iteration"],
        "stored_common_step_counter": done["common_step_counter"],
    }
    cfg["actual_evaluation_model"] = "fd60_resume500"
    cfg["worker_slot"] = "original"
    cfg["evaluation_type"] = "separate_runs_not_verified_paired"
    cfg["training_run"] = str(run)
    write_json(out / "manifest.json", cfg)
    print(f"FD60 EVALUATION DIRECTORY: {out}", flush=True)
    metrics = ("trials", "success_count", "success_pct", "final_held_success_pct",
               "first_held_time_mean_s", "final_height_mean_m", "final_tilt_mean_deg")
    summaries = []
    process_env = dict(os.environ)
    process_env.pop("MICRODUCK_WARM_START", None)
    process_env.update(PYTHONHASHSEED="42", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                       MUJOCO_EGL_DEVICE_ID="0", PYTHONDONTWRITEBYTECODE="1")
    for pose in ("sitting", "face_down", "face_up"):
        print(f"[EVAL START] fd60_resume500 / {pose}", flush=True)
        log_path = out / f"{pose}.log"
        with log_path.open("x", encoding="utf-8") as log:
            proc = subprocess.run(
                [sys.executable, "-u", str(out / "eval_compare.py"), str(out),
                 "--worker", "original", pose], cwd=str(project), env=process_env,
                stdout=log, stderr=subprocess.STDOUT, check=False,
            )
        if proc.returncode != 0:
            print(log_path.read_text(encoding="utf-8", errors="replace")[-8000:], flush=True)
            raise RuntimeError(f"Evaluation stopped for {pose}; see {log_path}")
        result_path = out / f"original__{pose}" / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        require(result["checkpoint_unchanged"] and result["normalization_frozen"],
                "Evaluation integrity checks failed")
        require(result["trials"] == 100 and result["pose"] == pose,
                "Unexpected trial count or pose")
        row = {"model": "fd60_resume500", "pose": pose,
               **{key: result[key] for key in metrics}}
        summaries.append(row)
        # Only this NEW evaluation directory receives generated results.
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"[EVAL DONE] {pose}: {result['success_count']}/100 "
              f"({result['success_pct']}%); tilt={result['final_tilt_mean_deg']:.2f} deg", flush=True)
    require(sha256(checkpoint) == done["sha256"], "Checkpoint changed during evaluation")
    for name, digest in manifest["source_file_sha256"].items():
        require(sha256(project / name) == digest, f"Source changed during evaluation: {name}")
    print(f"FD60 EVALUATION COMPLETE: {out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--evaluate":
        evaluate(sys.argv[2])
    else:
        main()
