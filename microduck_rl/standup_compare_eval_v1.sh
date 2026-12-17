#!/usr/bin/env bash
# Compare 3 existing StandUp checkpoints on the same 100 trials x 3 pose families.
# Run this file with bash, or paste this complete block into a Bash terminal.
(
  set -u
  set -o pipefail
  microduck_compare_project="${MICRODUCK_PROJECT_DIR:-$HOME/microduck_ws/microduck_rl}"
  if ! cd "$microduck_compare_project"; then
    printf 'Project directory not found: %s\n' "$microduck_compare_project" >&2
    exit 1
  fi
  if ! command -v uv >/dev/null 2>&1; then
    printf 'uv was not found in this terminal.\n' >&2
    exit 1
  fi
  for microduck_compare_input in \
    "logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt" \
    "logs/rsl_rl/microduck_stand/2026-10-26_13-47-43_upright15_resume500_ZTggiXSm/model_5498.pt" \
    "logs/rsl_rl/microduck_stand/2026-10-26_13-47-43_upright15_resume500_ZTggiXSm/report.txt" \
    "logs/rsl_rl/microduck_stand/2026-10-26_14-08-35_upright45_resume500_iPLktCxK/model_5498.pt" \
    "logs/rsl_rl/microduck_stand/2026-10-26_14-08-35_upright45_resume500_iPLktCxK/report.txt"
  do
    if [ ! -f "$microduck_compare_input" ]; then
      printf 'Required input not found: %s/%s\n' "$PWD" "$microduck_compare_input" >&2
      exit 1
    fi
  done
  mkdir -p "$PWD/logs/standup_compare" || exit 1
  microduck_compare_stamp="$(date +%Y-%m-%d_%H-%M-%S)"
  microduck_compare_out="$(mktemp -d "$PWD/logs/standup_compare/${microduck_compare_stamp}_three_models_100x3_XXXXXXXX")" || exit 1
  cat > "$microduck_compare_out/eval_compare.py" <<'MICRODUCK_COMPARE_EVAL_PY'
"""Paired, read-only StandUp evaluation: 3 checkpoints x 3 pose families x 100 trials.

The coordinator launches one fresh process per case. Only its newly supplied
output directory receives files; existing project sources and checkpoints are read.
The success rule and post-step hold counting match the original standup_eval.py.
"""

import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import traceback
from dataclasses import asdict, fields, is_dataclass
from importlib.metadata import version
from pathlib import Path

TASK = "Mjlab-StandUp-Flat-MicroDuck"
SEED, NUM_ENVS, COMMON_EVAL_COUNTER = 42, 100, 120000
MAX_TIME, HOLD_TIME, MIN_HEIGHT, MAX_TILT_DEG = 10.0, 1.0, 0.10, 20.0
ROOT = "logs/rsl_rl/microduck_stand/"
CHECKPOINTS = {
    "original": ROOT + "2026-10-17_01-54-50_microduck_stand/model_4999.pt",
    "baseline15": ROOT + "2026-10-26_13-47-43_upright15_resume500_ZTggiXSm/model_5498.pt",
    "upright45": ROOT + "2026-10-26_14-08-35_upright45_resume500_iPLktCxK/model_5498.pt",
}
POSES = {"sitting": "sitting_prob", "face_down": "face_down_prob", "face_up": "face_up_prob"}
ORIGINAL_SHA256 = "9ad3952c5fa00d5ebd0f901c27cc21a1d15873fe2dc38372617e3b8890352f3d"
SOURCE_FILES = ("src/mjlab_microduck/tasks/mdp.py",
                "src/mjlab_microduck/tasks/microduck_standup_env_cfg.py",
                "src/mjlab_microduck/tasks/__init__.py")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def config_value(value):
    """Record configs without process-specific function addresses."""
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: config_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): config_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [config_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(value):
        return value.__module__ + "." + value.__qualname__
    return re.sub(r"0x[0-9a-fA-F]+", "<address>", repr(value))


def validate_inputs(project):
    # CPU metadata reads only. No environment or CUDA context in the coordinator.
    import torch

    versions = {name: version(name) for name in
                ("mjlab", "rsl-rl-lib", "torch", "mujoco", "mujoco-warp")}
    sources = {name: sha256(project / name) for name in SOURCE_FILES}
    checkpoints, reports = {}, {}
    for label, relative in CHECKPOINTS.items():
        path = project / relative
        saved = torch.load(path, map_location="cpu", weights_only=False)
        iteration = int(saved["iter"])
        counter = int(saved["infos"]["env_state"]["common_step_counter"])
        expected = (4999, 120000) if label == "original" else (5498, 132000)
        require((iteration, counter) == expected, f"Unexpected checkpoint counters: {label}")
        for key in ("actor_state_dict", "critic_state_dict"):
            require(all(not torch.is_tensor(value) or not value.is_floating_point()
                        or bool(torch.isfinite(value).all()) for value in saved[key].values()),
                    f"Non-finite checkpoint state: {label}/{key}")
        checkpoints[label] = {"path": str(path), "sha256": sha256(path),
                              "iteration": iteration, "stored_common_step_counter": counter}
        del saved
    require(checkpoints["original"]["sha256"] == ORIGINAL_SHA256, "Original checkpoint hash changed")
    for label, prefix, upright in (("baseline15", "BASELINE", 1.5), ("upright45", "UPRIGHT45", 4.5)):
        path = Path(checkpoints[label]["path"]).parent / "report.txt"
        records = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith(prefix + " "):
                _, stage, payload = line.split(" ", 2)
                require(stage not in records, f"Duplicate report stage: {label}/{stage}")
                records[stage] = json.loads(payload)
        require(all(key in records for key in ("PLAN", "READY", "COMPLETE")) and
                not ({"ERROR", "CLOSE_ERROR"} & records.keys()), f"Incomplete training report: {label}")
        plan, ready, done = (records[key] for key in ("PLAN", "READY", "COMPLETE"))
        fixed = {"task": TASK, "seed": SEED, "num_envs": 4096, "additional_updates": 500,
                 "steps_per_env": 24, "upright_linear": upright, "source_iteration": 4999,
                 "source_common_step_counter": 120000, "source_sha256": ORIGINAL_SHA256}
        require(all(plan.get(key) == value for key, value in fixed.items()), f"Training PLAN mismatch: {label}")
        require(plan["versions"] == versions and plan["source_file_sha256"] == sources,
                f"Recorded package versions or project source hashes changed: {label}")
        require(Path(plan["source_checkpoint"]).resolve() == Path(checkpoints["original"]["path"]).resolve()
                and Path(plan["log_dir"]).resolve() == path.parent.resolve(), f"Training paths mismatch: {label}")
        require(ready["iteration"] == 4999 and ready["common_step_counter"] == 120000
                and len(ready["optimizer_lrs"]) == 1, f"Training starting state mismatch: {label}")
        require(all(math.isclose(float(value), .000170859375, rel_tol=1e-12) for value in
                    (plan["source_optimizer_lr"], ready["optimizer_lrs"][0], ready["algorithm_lr"])),
                f"Training starting learning rate mismatch: {label}")
        require(done["additional_updates"] == 500 and done["final_iteration"] == 5498
                and done["final_common_step_counter"] == 132000
                and done["original_checkpoint_unchanged"] is True
                and Path(done["final_checkpoint"]).resolve() == Path(checkpoints[label]["path"]).resolve()
                and all(done["final_finite"][key]["all_finite"] is True for key in ("actor", "critic")),
                f"Training completion mismatch: {label}")
        reports[label] = {"path": str(path), "sha256": sha256(path), "ready": ready}
    base, variant = (reports[label]["ready"] for label in ("baseline15", "upright45"))
    weights = dict(base["reward_weights"])
    require(weights["upright_linear"] == 1.5, "Baseline live weight was not 1.5")
    weights["upright_linear"] = 4.5
    require(variant["reward_weights"] == weights and variant["runner"] == base["runner"] and
            variant["ground_state_mix"] == base["ground_state_mix"] ==
            {"standing_prob": .15, "sitting_prob": .20, "face_down_prob": .30, "face_up_prob": .35},
            "The completed training runs differ beyond the intended reward weight")
    return {"versions": versions, "source_file_sha256": sources, "checkpoints": checkpoints,
            "training_reports": {label: {key: value for key, value in item.items() if key != "ready"}
                                 for label, item in reports.items()}, "runner": base["runner"]}


def summarize(rows):
    successes = [row for row in rows if int(row["success"])]
    return {"trials": len(rows), "success_count": len(successes),
            "success_pct": 100 * len(successes) / len(rows),
            "final_held_success_count": sum(int(row["final_held_success"]) for row in rows),
            "final_held_success_pct": 100 * sum(int(row["final_held_success"]) for row in rows) / len(rows),
            "final_upright_count": sum(int(row["final_upright"]) for row in rows),
            "first_held_time_mean_s": statistics.mean(float(row["recovery_time_s"]) for row in successes)
                                      if successes else None,
            "final_height_mean_m": statistics.mean(float(row["final_height_m"]) for row in rows),
            "final_tilt_mean_deg": statistics.mean(float(row["final_tilt_deg"]) for row in rows)}


def paired_counts(left, right, metric):
    require([(row["pose"], int(row["trial"])) for row in left] ==
            [(row["pose"], int(row["trial"])) for row in right], "Trial pairing order mismatch")
    a, b = [bool(int(row[metric])) for row in left], [bool(int(row[metric])) for row in right]
    return {"both_success": sum(x and y for x, y in zip(a, b)),
            "left_only": sum(x and not y for x, y in zip(a, b)),
            "right_only": sum(y and not x for x, y in zip(a, b)),
            "neither": sum(not x and not y for x, y in zip(a, b)),
            "right_minus_left_pp": 100 * (sum(b) - sum(a)) / len(a)}


def write_csv(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def array_manifest(arrays):
    return {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                   "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
            for name, value in sorted(arrays.items())}


def compare_arrays(arrays, reference_path, tolerance_fields=()):
    import numpy as np

    with np.load(reference_path, allow_pickle=False) as reference:
        require(set(arrays) == set(reference.files), "Fingerprint field availability differs")
        exact_bits, tolerance_used, mismatches = True, {}, []
        for name, actual in arrays.items():
            expected = reference[name]
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                mismatches.append(name + ":shape_or_dtype")
                continue
            same_bits = actual.tobytes() == expected.tobytes()
            exact_bits = exact_bits and same_bits
            if same_bits or np.array_equal(actual, expected):
                continue
            if name in tolerance_fields and actual.dtype.kind == "f" and np.allclose(
                    actual, expected, rtol=0.0, atol=1e-6, equal_nan=False):
                tolerance_used[name] = float(np.max(np.abs(actual - expected)))
            else:
                mismatches.append(name)
        require(not mismatches, "Paired input mismatch: " + ", ".join(mismatches))
    return {"matched": True, "bit_exact": exact_bits, "derived_float_atol": 1e-6,
            "tolerance_used_max_abs": tolerance_used}


def run_worker(out, label, pose):
    import random
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends

    case = out / (label + "__" + pose)
    case.mkdir()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    source = manifest["checkpoints"][label]
    checkpoint = Path(source["path"])
    raw = env = None
    try:
        require(torch.cuda.is_available(), "CUDA is unavailable; evaluation requires cuda:0")
        require(sha256(checkpoint) == source["sha256"], "Checkpoint changed before evaluation")
        configure_torch_backends()
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        cfg, agent_cfg = load_env_cfg(TASK, play=True), load_rl_cfg(TASK)
        cfg.seed = agent_cfg.seed = SEED
        cfg.scene.num_envs, cfg.auto_reset = NUM_ENVS, False
        cfg.curriculum, cfg.terminations = {}, {}
        cfg.events.pop("push_robot", None)
        cfg.rewards["upright_linear"].weight = 1.5  # Same evaluation rewards for all models.
        agent_cfg.logger, agent_cfg.upload_model = "tensorboard", False
        pose_params = cfg.events["set_ground_state"].params
        for key in ("sitting_prob", "face_down_prob", "face_up_prob", "standing_prob"):
            pose_params[key] = float(key == POSES[pose])
        terms = cfg.observations["actor"].terms
        require(list(terms) == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
                                "actions", "command", "head_command", "body_command"],
                "The verified 61-dimensional actor observation layout changed")
        for name, command_name in (("command", "twist"), ("head_command", "head_pose"),
                                   ("body_command", "body_pose")):
            term = terms[name]
            require(term.func.__module__ + "." + term.func.__name__ ==
                    "mjlab.envs.mdp.observations.generated_commands" and
                    term.params["command_name"] == command_name and
                    all(getattr(term, key) is None for key in ("noise", "clip", "scale")) and
                    all(getattr(term, key) == 0 for key in ("delay_min_lag", "delay_max_lag", "history_length")),
                    "Command observation is no longer an unmodified raw command")
        twist = cfg.commands["twist"]
        require(not twist.heading_command and twist.rel_world_envs == 0 and
                twist.rel_heading_envs == 0 and twist.init_velocity_prob == 0,
                "The verified state-independent command configuration changed")
        config = config_value({"commands": cfg.commands, "actions": cfg.actions, "events": cfg.events,
                               "observations": cfg.observations, "clip_actions": agent_cfg.clip_actions,
                               "reward_weights": {name: float(term.weight) for name, term in cfg.rewards.items()
                                                  if term is not None}, "pose_family": pose})
        raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        require(runner_cls.__module__ + "." + runner_cls.__qualname__ == manifest["runner"],
                "Actual runner class changed since training")
        runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
        require(int(raw.common_step_counter) == source["stored_common_step_counter"],
                "Actor-only load did not restore the recorded environment counter")
        raw.common_step_counter = COMMON_EVAL_COUNTER
        policy = runner.get_inference_policy(device="cuda:0")
        require(isinstance(policy, torch.nn.Module), "Inference policy is not the verified module type")
        policy.eval()
        require(all(not module.training for module in policy.modules()), "Policy is not entirely in eval mode")
        norm_before = {name: value.detach().cpu().clone() for name, value in policy.named_buffers()
                       if re.search(r"norm|mean|var|count|std", name, re.I)}
        require(bool(norm_before), "Normalizer buffers are unavailable for the frozen-state check")
        reset = env.reset()
        obs = reset[0] if isinstance(reset, tuple) else reset
        require(tuple(obs["actor"].shape) == (NUM_ENVS, 61), "Actor observation shape changed")
        require(int(raw.common_step_counter) == COMMON_EVAL_COUNTER, "Reset changed the common evaluation counter")
        require(float(raw.reward_manager.get_term_cfg("upright_linear").weight) == 1.5,
                "Common evaluation reward weight changed")
        robot = raw.scene["robot"]
        dt = float(raw.step_dt)
        require(math.isfinite(dt) and dt > 0, "Invalid environment step duration")
        steps, hold_steps = math.ceil(MAX_TIME / dt), math.ceil(HOLD_TIME / dt)
        config.update({"step_dt": dt, "steps": steps, "hold_steps": hold_steps,
                       "seed": SEED, "num_envs": NUM_ENVS, "common_step_counter": COMMON_EVAL_COUNTER,
                       "auto_reset": False, "curriculum": {}, "terminations": {}, "push_robot": False})

        def array(value):
            if not torch.is_tensor(value) and hasattr(value, "_tensor"):
                value = value[...]  # Installed mjlab TorchArray bridge, verified by v2.
            if torch.is_tensor(value):
                value = value.detach().cpu().numpy()
            result = np.array(value, copy=True)
            require(result.dtype.kind in "biuf" and bool(np.isfinite(result).all()), "Invalid fingerprint array")
            return result

        initial = {"sim.data.qpos": array(raw.sim.data.qpos), "sim.data.qvel": array(raw.sim.data.qvel),
                   "actor_obs_raw": array(obs["actor"]), "episode_length_buf": array(raw.episode_length_buf),
                   "sim_step_counter": array(raw._sim_step_counter)}
        derived = {"actor_obs_raw"}
        for name in ("root_link_pos_w", "root_link_quat_w", "root_link_lin_vel_w", "root_link_ang_vel_w",
                     "joint_pos", "joint_vel", "joint_pos_biased", "default_joint_pos", "encoder_bias"):
            initial["robot.data." + name] = array(getattr(robot.data, name))
            if name != "encoder_bias":
                derived.add("robot.data." + name)
        initial["robot.data.model.body_ipos"] = array(robot.data.model.body_ipos)
        initial["action_manager._terms[joint_pos]._offset"] = array(raw.action_manager._terms["joint_pos"]._offset)
        actuators = robot.actuators
        for index, actuator in (actuators.items() if isinstance(actuators, dict) else enumerate(actuators)):
            for name in ("vin_tensor", "vin_drop_gain", "kp_scale", "kd_scale", "friction_scale", "_prev_motor_torque"):
                initial[f"actuator[{index}].{name}"] = array(getattr(actuator, name))
        unavailable = []
        for name in ("dof_frictionloss", "dof_damping", "dof_armature", "geom_friction",
                     "body_mass", "body_inertia", "body_iquat", "body_ipos"):
            try:
                initial["sim.model." + name] = array(getattr(raw.sim.model, name))
            except (AttributeError, TypeError) as exc:
                unavailable.append({"field": "sim.model." + name, "reason": type(exc).__name__})
        initial["rng_cpu"] = array(torch.get_rng_state())
        initial["rng_cuda"] = array(torch.cuda.get_rng_state("cuda:0"))
        with (case / "initial.npz").open("xb") as stream:
            np.savez_compressed(stream, **initial)
        write_json(case / "initial.json", {"config": config, "fields": array_manifest(initial),
                                           "unavailable_optional_fields": unavailable})
        reference = out / ("original__" + pose)
        pairing = {"reference": True, "matched": True, "bit_exact": True, "tolerance_used_max_abs": {}}
        if label != "original":
            reference_meta = json.loads((reference / "initial.json").read_text(encoding="utf-8"))
            require(config == reference_meta["config"] and unavailable == reference_meta["unavailable_optional_fields"],
                    "Evaluation configs or fingerprint field availability differ")
            pairing = compare_arrays(initial, reference / "initial.npz", derived)
        print("COMPARE WORKER_READY " + json.dumps({"model": label, "pose": pose, "initial_pairing": pairing,
              "step_dt": dt, "steps": steps, "hold_steps": hold_steps}), flush=True)
        consecutive = torch.zeros(NUM_ENVS, dtype=torch.long, device="cuda:0")
        success = torch.zeros(NUM_ENVS, dtype=torch.bool, device="cuda:0")
        recovery_time = torch.full((NUM_ENVS,), float("nan"), device="cuda:0")
        commands = [obs["actor"][:, 48:61].detach().clone()]
        with torch.inference_mode():
            for step in range(steps):
                actions = policy(obs)
                require(bool(torch.isfinite(actions).all()), "Policy produced non-finite actions")
                obs, _, dones, _ = env.step(actions)
                require(bool(torch.isfinite(obs["actor"]).all()), "Non-finite raw actor observation")
                require(not bool(dones.any()), "Unexpected termination or reset during evaluation")
                height = robot.data.root_link_pos_w[:, 2]
                tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)))
                require(bool(torch.isfinite(height).all() & torch.isfinite(tilt).all()), "Non-finite physical state")
                upright = (height >= MIN_HEIGHT) & (tilt <= MAX_TILT_DEG)
                consecutive = torch.where(upright, consecutive + 1, torch.zeros_like(consecutive))
                newly_successful = (consecutive >= hold_steps) & ~success
                recovery_time[newly_successful] = (step + 1) * dt
                success |= newly_successful
                commands.append(obs["actor"][:, 48:61].detach().clone())
        norm_after = dict(policy.named_buffers())
        require(all(name in norm_after and torch.equal(before, norm_after[name].detach().cpu())
                    for name, before in norm_before.items()), "Inference changed normalization buffers")
        require(all(not module.training for module in policy.modules()), "Policy left eval mode")
        require(int(raw.common_step_counter) == COMMON_EVAL_COUNTER + steps, "Unexpected evaluation step count")
        final = {"success": success, "final_held_success": consecutive >= hold_steps,
                 "final_upright": upright, "recovery_time_s": recovery_time,
                 "final_height_m": height, "final_tilt_deg": tilt, "final_held_run_s": consecutive * dt}
        values = {key: value.detach().cpu().tolist() for key, value in final.items()}
        rows = [{"model": label, "pose": pose, "trial": i + 1,
                 "success": int(values["success"][i]),
                 "final_held_success": int(values["final_held_success"][i]),
                 "final_upright": int(values["final_upright"][i]),
                 "recovery_time_s": values["recovery_time_s"][i] if values["success"][i] else "",
                 "final_height_m": values["final_height_m"][i], "final_tilt_deg": values["final_tilt_deg"][i],
                 "final_held_run_s": values["final_held_run_s"][i]} for i in range(NUM_ENVS)]
        write_csv(case / "trials.csv", rows)
        command_arrays = {"raw_commands_t0_through_final": array(torch.stack(commands))}
        with (case / "commands.npz").open("xb") as stream:
            np.savez_compressed(stream, **command_arrays)
        command_pairing = {"reference": True, "matched": True, "bit_exact": True}
        if label != "original":
            command_pairing = compare_arrays(command_arrays, reference / "commands.npz")
        require(sha256(checkpoint) == source["sha256"], "Checkpoint changed during evaluation")
        write_json(case / "result.json", {"model": label, "pose": pose, **summarize(rows),
                   "step_dt": dt, "actual_horizon_s": steps * dt, "hold_steps": hold_steps,
                   "initial_pairing": pairing, "command_pairing": command_pairing,
                   "command_fields": array_manifest(command_arrays), "normalization_frozen": True,
                   "normalization_buffers": list(norm_before), "checkpoint_unchanged": True,
                   "stored_common_step_counter": source["stored_common_step_counter"],
                   "evaluation_start_common_step_counter": COMMON_EVAL_COUNTER,
                   "unavailable_optional_fields": unavailable})
    finally:
        if env is not None:
            env.close()
        elif raw is not None:
            raw.close()


def coordinate(out):
    project = Path.cwd().resolve()
    with (out / "report.txt").open("x", encoding="utf-8") as report:
        def emit(stage, data):
            line = "COMPARE " + stage + " " + json.dumps(data, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            report.write(line + "\n")
            report.flush()

        try:
            manifest = validate_inputs(project)
            manifest["script_sha256"] = sha256(__file__)
            write_json(out / "manifest.json", manifest)
            emit("PLAN", {"task": TASK, "seed": SEED, "models": list(CHECKPOINTS), "pose_families": list(POSES),
                 "trials_per_case": NUM_ENVS, "total_trials": 900, "max_time_s": MAX_TIME,
                 "minimum_height_m": MIN_HEIGHT, "maximum_tilt_deg": MAX_TILT_DEG, "hold_time_s": HOLD_TIME,
                 "success": "At any post-step sample, upright for ceil(1/step_dt) consecutive samples",
                 "recovery_time": "Time when the first successful hold is completed; successful trials only",
                 "final_held_success": "The final consecutive upright run reaches the same hold threshold",
                 "common_evaluation_counter": COMMON_EVAL_COUNTER, "fresh_worker_per_case": True,
                 "unchanged_play_settings": "Other domain randomization and sampled commands remain enabled",
                 "pose_family_note": "face_up uses the existing roll range, not only a perfectly flat back pose",
                 "output_directory": str(out)})
            emit("INPUTS_VERIFIED", manifest)
            all_rows, summaries = [], []
            for pose in POSES:
                for label in CHECKPOINTS:
                    emit("CASE_START", {"model": label, "pose": pose})
                    case = out / (label + "__" + pose)
                    try:
                        subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), str(out), "--worker", label, pose],
                                       check=True, env={**os.environ, "PYTHONHASHSEED": str(SEED)})
                    except subprocess.CalledProcessError:
                        if (case / "error.json").is_file():
                            emit("WORKER_ERROR", json.loads((case / "error.json").read_text(encoding="utf-8")))
                        raise
                    result = json.loads((case / "result.json").read_text(encoding="utf-8"))
                    with (case / "trials.csv").open(newline="", encoding="utf-8") as stream:
                        all_rows.extend(csv.DictReader(stream))
                    summaries.append({key: result[key] for key in ("model", "pose", *summarize(all_rows[-NUM_ENVS:]))})
                    emit("CASE", {key: value for key, value in result.items() if key != "command_fields"})
            write_csv(out / "trials.csv", all_rows)
            write_csv(out / "summary.csv", summaries)
            for pose in (*POSES, "all"):
                selected = {label: [row for row in all_rows if row["model"] == label and
                                    (pose == "all" or row["pose"] == pose)] for label in CHECKPOINTS}
                for left, right in (("original", "baseline15"), ("original", "upright45"), ("baseline15", "upright45")):
                    emit("PAIRED", {"pose": pose, "left": left, "right": right,
                         **{metric: paired_counts(selected[left], selected[right], metric)
                            for metric in ("success", "final_held_success")}})
            for label in CHECKPOINTS:
                emit("TOTAL", {"model": label, **summarize([row for row in all_rows if row["model"] == label])})
            require(all(sha256(item["path"]) == item["sha256"] for item in manifest["checkpoints"].values()),
                    "A checkpoint changed during the comparison")
            require(all(sha256(project / name) == digest for name, digest in manifest["source_file_sha256"].items()),
                    "A recorded source file changed during the comparison")
            require(all(sha256(item["path"]) == item["sha256"] for item in manifest["training_reports"].values()),
                    "A training report changed during the comparison")
            emit("COMPLETE", {"cases": len(summaries), "trials": len(all_rows), "all_pairing_checks_passed": True,
                 "checkpoints_sources_reports_unchanged": True, "report": str(out / "report.txt"),
                 "per_trial_csv": str(out / "trials.csv"), "summary_csv": str(out / "summary.csv")})
        except BaseException as exc:
            emit("ERROR", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
            raise


def main():
    require(len(sys.argv) in (2, 5), "Usage: python standup_compare_eval_v1.py NEW_OUTPUT_DIR")
    out = Path(sys.argv[1]).expanduser().resolve(strict=True)
    require(out.is_dir(), "Output path must be a newly created directory")
    for relative in CHECKPOINTS.values():
        protected = Path(relative).resolve().parent
        require(out != protected and protected not in out.parents, "An existing checkpoint directory cannot receive outputs")
    os.environ.pop("MICRODUCK_WARM_START", None)
    os.environ["MUJOCO_GL"], os.environ["MUJOCO_EGL_DEVICE_ID"] = "egl", "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    if len(sys.argv) == 5:
        require(sys.argv[2] == "--worker" and sys.argv[3] in CHECKPOINTS and sys.argv[4] in POSES, "Invalid worker arguments")
        try:
            run_worker(out, sys.argv[3], sys.argv[4])
        except BaseException as exc:
            error = {"model": sys.argv[3], "pose": sys.argv[4], "type": type(exc).__name__,
                     "message": str(exc), "traceback": traceback.format_exc()}
            case = out / (sys.argv[3] + "__" + sys.argv[4])
            if case.is_dir() and not (case / "error.json").exists():
                write_json(case / "error.json", error)
            print("COMPARE WORKER_ERROR " + json.dumps(error, ensure_ascii=False), flush=True)
            raise
    else:
        coordinate(out)


if __name__ == "__main__":
    main()
MICRODUCK_COMPARE_EVAL_PY
  printf 'Comparison output: %s\n' "$microduck_compare_out"
  env -u MICRODUCK_WARM_START PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 \
    uv run --no-sync python -u "$microduck_compare_out/eval_compare.py" "$microduck_compare_out" 2>&1 \
    | tee "$microduck_compare_out/full.log" \
    | awk '/^COMPARE / { print; fflush() }'
  microduck_compare_status=("${PIPESTATUS[@]}")
  microduck_compare_exit="${microduck_compare_status[0]}"
  if [ "$microduck_compare_exit" -eq 0 ] && { [ "${microduck_compare_status[1]}" -ne 0 ] || [ "${microduck_compare_status[2]}" -ne 0 ]; }; then
    microduck_compare_exit=1
  fi
  if [ "$microduck_compare_exit" -ne 0 ]; then
    printf '\nComparison did not complete (exit %s). Last log lines:\n' "$microduck_compare_exit" >&2
    tail -n 70 "$microduck_compare_out/full.log" >&2
  fi
  printf '\nReport to attach: %s/report.txt\n' "$microduck_compare_out"
  printf 'Per-trial data: %s/trials.csv\n' "$microduck_compare_out"
  printf 'Summary table: %s/summary.csv\n' "$microduck_compare_out"
  printf 'Full console log: %s/full.log\n' "$microduck_compare_out"
  exit "$microduck_compare_exit"
)
