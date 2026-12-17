#!/usr/bin/env bash
# MicroDuck StandUp physical-state probe v2. Safe to run or paste into Bash.
# Creates a new unique diagnostics directory. Does not edit existing sources,
# checkpoints, or evaluation results. It runs inference, never training.
(
  cd "$HOME/microduck_ws/microduck_rl" || exit 1

  if [ ! -f "logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt" ]; then
    printf 'Checkpoint not found in the project directory. No rollout started.\n' >&2
    exit 1
  fi

  mkdir -p logs/diagnostics || exit 1
  microduck_probe_dir="$(mktemp -d "$PWD/logs/diagnostics/standup_physics_v2_XXXXXXXX")" || exit 1

  cat > "$microduck_probe_dir/probe.py" <<'MICRODUCK_PY'
"""StandUp physical-state probe v2: named body contacts and BAM current limits.

Initialization and policy loading follow the user's existing standup_trace.py.
No training, checkpoint saving, source editing, or old evaluation-file import.
Numeric channels retain their real attribute names; ctrl/actuator_force are
not relabelled as joint torque. Samples are at policy-step boundaries.
"""

import copy
import inspect
import json
import math
import re
from dataclasses import asdict, is_dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-StandUp-Flat-MicroDuck"
CKPT = Path("logs/rsl_rl/microduck_stand/"
            "2026-10-17_01-54-50_microduck_stand/model_4999.pt")
N_ENVS = 32
DEVICE = "cuda:0"
SAMPLE_TIMES = (0.0, 0.5, 1.0, 3.0, 10.0)
DIAG_SENSOR = "standup_diagnostic_ground_v2"
SEEN_SOURCE = set()


def emit(kind, value):
    print(kind + " " + json.dumps(value, ensure_ascii=False, default=str), flush=True)


def get(obj, name):
    """Feature-detect an installed attribute, including dynamic array views."""
    if obj is None:
        return None
    try:
        return getattr(obj, name)
    except AttributeError:
        return None
    except Exception as exc:
        emit("UNAVAILABLE", {"class": type(obj).__name__, "field": name,
                             "error": repr(exc)})
        return None


def numeric(value):
    if value is None or callable(value):
        return None
    try:
        if type(value).__module__.startswith("bam") and hasattr(value, "value"):
            value = value.value
        # The installed BamActuator._as_tensor source confirms this bridge:
        # mjlab TorchArray[...] returns the underlying torch.Tensor.
        if not torch.is_tensor(value) and hasattr(value, "_tensor"):
            value = value[...]
        if torch.is_tensor(value):
            result = {"shape": list(value.shape), "dtype": str(value.dtype)}
            if value.numel() > 250000:
                return dict(result, unavailable="too_large_for_diagnostic_snapshot")
            tensor = value.detach().cpu()
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            arr = tensor.numpy()
        elif isinstance(value, (np.ndarray, np.number, int, float, bool, list, tuple)):
            arr = np.asarray(value)
            result = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
            if arr.size > 250000:
                return dict(result, unavailable="too_large_for_diagnostic_snapshot")
        else:
            return {"unavailable": "non_numeric_or_unsupported_type",
                    "type": type(value).__module__ + "." + type(value).__qualname__}
        if arr.dtype.kind not in "biuf":
            return dict(result, unavailable="non_numeric_dtype")
        result["values"] = arr.tolist()
        return result
    except Exception as exc:
        return {"unavailable": repr(exc), "type": str(type(value))}


def fields(obj, pattern):
    out = {}
    if obj is not None:
        # MuJoCo's array-view wrappers may expose these documented attributes
        # dynamically, without listing them in dir(). getattr still verifies
        # whether each one actually exists in this installation.
        names = set(dir(obj)) | {"ctrl", "qfrc_actuator", "qfrc_passive",
                                "qfrc_constraint", "qfrc_bias",
                                "dof_frictionloss", "dof_damping",
                                "jnt_range", "jnt_limited", "actuator_gear",
                                "actuator_forcelimited", "actuator_forcerange",
                                "actuator_ctrllimited", "actuator_ctrlrange"}
        for name in sorted(names):
            if name != "joint_torques" and not name.startswith("__") and re.search(pattern, name):
                value = numeric(get(obj, name))
                if value is not None:
                    out[name] = value
    return out


def source(label, obj):
    if obj is None:
        return
    target = obj if inspect.isroutine(obj) or inspect.isclass(obj) else type(obj)
    if target in SEEN_SOURCE:
        return
    SEEN_SOURCE.add(target)
    try:
        emit("SOURCE", {"label": label, "file": inspect.getsourcefile(target),
                        "code": inspect.getsource(target)})
    except (OSError, TypeError) as exc:
        emit("UNAVAILABLE", {"source": label, "error": repr(exc)})


def members(value):
    if isinstance(value, dict):
        return list(value.items())
    if isinstance(value, (list, tuple)):
        return list(enumerate(value))
    return []


def edit_cfg(obj, **changes):
    obj = copy.deepcopy(obj)
    if is_dataclass(obj):
        return replace(obj, **changes)
    result = copy.deepcopy(obj)
    for name, value in changes.items():
        if name not in dir(result):
            raise AttributeError(name)
        setattr(result, name, value)
    return result


def add_measurement_sensor(cfg):
    """Clone the existing sensor and select named bodies, not unnamed geoms.

    The uploaded installed ContactSensor source supports mode='body'. The
    uploaded model has 15 unique body names but 79 unnamed geoms; geom='.*'
    generated duplicate sensor names in v1.
    """
    try:
        original = cfg.scene.sensors
        foot = next(s for s in original if get(s, "name") == "feet_ground_contact")
        if get(foot.primary, "mode") != "geom":
            raise ValueError("feet sensor primary is not geom; keep original sensors")
        if any(get(s, "name") == DIAG_SENSOR for s in original):
            raise ValueError("diagnostic sensor name already exists")
        added = edit_cfg(foot, name=DIAG_SENSOR, track_air_time=False,
                         primary=edit_cfg(foot.primary, mode="body", pattern=r".+"))
        sensors = list(original) + [added]
        cfg.scene.sensors = tuple(sensors) if isinstance(original, tuple) else sensors
        emit("MEASUREMENT_SENSOR", {"added": True, "cfg": repr(added)})
        return True
    except Exception as exc:
        emit("MEASUREMENT_SENSOR", {"added": False, "reason": repr(exc)})
        return False


def discover(raw, cfg):
    robot = raw.scene["robot"]
    channels = {"robot.data": (robot.data, r"^(joint_|default_joint_|soft_joint_|actuator_|qfrc_)")}
    source("EntityData", robot.data)
    source("environment_step", raw.step)
    emit("ROBOT_NAMES", {name: get(robot, name) for name in
         ("joint_names", "actuator_names", "body_names", "geom_names")})
    indexing = get(robot, "indexing")
    if indexing is not None:
        emit("ENTITY_INDEXING", fields(indexing, r"."))

    actuators = get(robot, "actuators")
    if actuators is None:
        actuators = get(robot, "_actuators")
    for name, actuator in members(actuators):
        label = f"actuator[{name}]"
        channels[label] = (actuator, r"target|torque|effort|limit|ctrl|voltage|vin|current|force|delay|lag|kp|kd|friction|_dt")
        emit("ACTUATOR", {"label": label, "class": type(actuator).__qualname__,
             "cfg": repr(get(actuator, "cfg")),
             "target_ids": numeric(get(actuator, "target_ids")),
             "actuator_ids": numeric(get(actuator, "actuator_ids"))})
        for cls in type(actuator).__mro__:
            if cls.__module__.startswith(("mjlab", "mjlab_microduck", "bam")):
                source(label, cls)
        state = get(actuator, "__dict__")
        for child_name, child in state.items() if isinstance(state, dict) else []:
            if type(child).__module__.startswith(("bam", "mjlab.actuator")):
                child_label = f"{label}.{child_name}"
                source(child_label, child)
                channels[child_label] = (child, r"target|torque|effort|limit|ctrl|voltage|vin|current|force")
        # This nesting is verified in the uploaded installed BamActuator.compute:
        # bam = self._bam_model; act = bam.actuator; act.compute_control(...).
        bam_model = get(actuator, "_bam_model")
        motor = get(bam_model, "actuator")
        if motor is not None:
            motor_label = label + "._bam_model.actuator"
            for cls in type(motor).__mro__:
                if cls.__module__.startswith("bam"):
                    source(motor_label, cls)
            # Inspect this one motor-law object's actual numeric fields so a
            # limit called imax/i_max is not missed by guessing its spelling.
            channels[motor_label] = (motor, r".")
            emit("MOTOR_LAW", {"label": motor_label,
                 "class": type(motor).__module__ + "." + type(motor).__qualname__})
        model_parameters = {}
        model_state = get(bam_model, "__dict__")
        for param_name, param in model_state.items() if isinstance(model_state, dict) else []:
            value = get(param, "value")
            if value is not None:
                model_parameters[param_name] = numeric(value)
        emit("BAM_PARAMETERS", {"label": label, "parameters": model_parameters})
    if not members(actuators):
        emit("UNAVAILABLE", {"item": "actuator object container"})

    manager = get(raw, "action_manager")
    manager_state = get(manager, "__dict__")
    for name, value in manager_state.items() if isinstance(manager_state, dict) else []:
        if "term" in name:
            for key, term in members(value):
                if type(term).__module__.startswith(("mjlab", "mjlab_microduck")):
                    label = f"action_manager.{name}[{key}]"
                    for cls in type(term).__mro__:
                        if cls.__module__.startswith(("mjlab", "mjlab_microduck")):
                            source(label, cls)
                    channels[label] = (term, r"action|target|scale|offset|clip")

    for sensor_cfg in cfg.scene.sensors:
        name = sensor_cfg.name
        try:
            sensor = raw.scene[name]
        except Exception as exc:
            emit("SENSOR_LOOKUP", {"name": name, "direct_lookup_error": repr(exc)})
            sensor_map = get(raw.scene, "sensors")
            sensor = sensor_map.get(name) if isinstance(sensor_map, dict) else None
        data = get(sensor, "data")
        if data is None:
            emit("UNAVAILABLE", {"sensor": name})
            continue
        for cls in type(sensor).__mro__:
            if cls.__module__.startswith(("mjlab", "mjlab_microduck")):
                source(f"sensor[{name}]", cls)
        # mjlab 1.3.0 has no primary_names property. Its actual _slots order
        # is exactly the per-field concatenation order in _extract_sensor_data.
        axes_by_field = {}
        slots = get(sensor, "_slots")
        for slot in slots if isinstance(slots, (list, tuple)) else []:
            field_name, primary_name = get(slot, "field_name"), get(slot, "primary_name")
            axes_by_field.setdefault(str(field_name), []).append(primary_name)
        emit("SENSOR", {"name": name, "primary_names": get(sensor, "primary_names"),
                        "axis_names_by_field": axes_by_field,
                        "num_slots": get(sensor_cfg, "num_slots"),
                        "cfg": repr(sensor_cfg),
                        "index_fields": fields(sensor, r"id|index|indices")})
        channels[f"sensor[{name}].data"] = (sensor, "__sensor_data__")
        if name == DIAG_SENSOR:
            axis_names = axes_by_field.get("found", [])
            found, force = get(data, "found"), get(data, "force")
            found_shape = tuple(get(found, "shape") or ())
            force_shape = tuple(get(force, "shape") or ())
            ready = (len(axis_names) == 15 and all(axis_names)
                     and len(set(axis_names)) == 15
                     and axis_names == axes_by_field.get("force", [])
                     and found_shape == (N_ENVS, 15)
                     and force_shape == (N_ENVS, 15, 3))
            if ready:
                print("DIAG BODY_CONTACT_SENSOR_READY bodies=15", flush=True)
            else:
                emit("UNAVAILABLE", {"item": "body contact axis verification",
                     "names": axis_names, "found_shape": found_shape,
                     "force_shape": force_shape})

    sim = get(raw, "sim")
    sim_data = get(sim, "data")
    if sim_data is not None:
        channels["sim.data"] = (sim_data, r"^(ctrl|qfrc_actuator|qfrc_passive|qfrc_constraint|qfrc_bias)$")
    model = get(sim, "mj_model")
    if model is None:
        model = get(sim, "_mj_model")
    if model is not None:
        emit("MODEL_ARRAYS", fields(model, r"^(jnt_(type|range|limited|dofadr|qposadr|actfrc.*)|actuator_(trnid|trntype|gear|forcelimited|forcerange|ctrllimited|ctrlrange)|geom_bodyid|body_parentid)$"))
        # Name-accessor methods below are MuJoCo model methods, used only when present.
        for count_name, accessor in (("njnt", "joint"), ("nu", "actuator"),
                                     ("ngeom", "geom"), ("nbody", "body")):
            count, method = get(model, count_name), get(model, accessor)
            if isinstance(count, int) and callable(method):
                emit("MODEL_NAMES", {"axis": accessor,
                     "names": [get(method(i), "name") for i in range(count)]})
    runtime_model = get(sim, "model")
    if runtime_model is not None:
        emit("RUNTIME_MODEL_LIMITS", fields(runtime_model, r"^(jnt_(range|limited|actfrc.*)|actuator_(gear|forcelimited|forcerange|ctrllimited|ctrlrange))$"))
        channels["sim.model_friction"] = (runtime_model, r"^(dof_frictionloss|dof_damping)$")
    emit("CHANNELS", {label: {"class": type(obj).__module__ + "." + type(obj).__qualname__,
                             "matching_fields": [n for n in dir(obj) if re.search(pattern, n)]}
                      for label, (obj, pattern) in channels.items()})
    return channels


def normalization_buffers(module):
    if not isinstance(module, torch.nn.Module):
        return {}
    return {name: value.detach().cpu().clone() for name, value in module.named_buffers()
            if re.search(r"norm|mean|var|count|std", name, re.I)}


def evaluation_cfg(probability_key):
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = N_ENVS
    cfg.seed = 42
    cfg.auto_reset = False
    cfg.curriculum = {}
    cfg.terminations = {}
    cfg.events.pop("push_robot", None)
    params = cfg.events["set_ground_state"].params
    for key in ("sitting_prob", "face_down_prob", "face_up_prob", "standing_prob"):
        params[key] = float(key == probability_key)
    return cfg


def evaluate(pose, probability_key):
    cfg = evaluation_cfg(probability_key)
    sensor_added = add_measurement_sensor(cfg)
    emit("EVAL_CONFIG", {"pose": pose, "seed": cfg.seed, "num_envs": N_ENVS,
         "set_ground_state": repr(cfg.events["set_ground_state"].params), "actions": repr(cfg.actions),
         "commands": repr(cfg.commands), "events": repr(cfg.events)})
    agent_cfg = load_rl_cfg(TASK)
    try:
        raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    except (ValueError, KeyError, TypeError) as exc:
        if not sensor_added:
            raise
        emit("MEASUREMENT_SENSOR_FALLBACK", {"reason": repr(exc),
              "cause_confirmed": False,
              "action": "retry fresh original config without extra sensor; extra ground contacts unavailable"})
        cfg = evaluation_cfg(probability_key)
        raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
    env = None
    try:
        env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent_cfg), device=DEVICE)
        runner.load(str(CKPT), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
        source("get_inference_policy", runner.get_inference_policy)
        policy = runner.get_inference_policy(device=DEVICE)
        module = policy if isinstance(policy, torch.nn.Module) else getattr(policy, "__self__", None)
        if isinstance(module, torch.nn.Module):
            training_before = module.training
            norm_modes_before = {n: m.training for n, m in module.named_modules()
                                 if "norm" in (n + type(m).__name__).lower()}
            module.eval()
            emit("POLICY_MODE", {"training_before_eval": training_before,
                 "training_after_eval": module.training,
                 "normalizers_before_eval": norm_modes_before,
                 "mode_changed_for_inference": training_before or any(norm_modes_before.values())})
        else:
            emit("UNAVAILABLE", {"item": "direct policy module for normalization-mode check",
                                 "policy_type": str(type(policy))})
        norm_before = normalization_buffers(module)
        reset = env.reset()
        obs = reset[0] if isinstance(reset, tuple) else reset
        robot = raw.scene["robot"]
        channels = discover(raw, cfg)
        dt = float(raw.step_dt)
        samples = {round(t / dt) for t in SAMPLE_TIMES}
        samples.add(math.ceil(10.0 / dt))
        previous = None
        delta_sum, delta_count = 0.0, 0

        def snapshot(step, actions):
            height = robot.data.root_link_pos_w[:, 2]
            tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
            summary = {"pose": pose, "step": step, "time_s": step * dt,
                 "height_mean_m": height.mean().item(), "tilt_mean_deg": tilt.mean().item(),
                 "instant_upright_pct": (((height >= .10) & (tilt <= 20)).float().mean() * 100).item(),
                 "window_raw_action_delta2": delta_sum / max(delta_count, 1)}
            print(f"DIAG {pose} t={step * dt:.2f}s height={summary['height_mean_m']:.4f}m "
                  f"tilt={summary['tilt_mean_deg']:.2f}deg upright={summary['instant_upright_pct']:.1f}%", flush=True)
            record = {"summary": summary, "height": numeric(height), "tilt": numeric(tilt),
                      "raw_policy_action": numeric(actions), "measurements": {}}
            for label, (obj, pattern) in channels.items():
                if pattern == "__sensor_data__":
                    obj, pattern = get(obj, "data"), r"^(found|force|torque|dist|pos|normal)$"
                record["measurements"][label] = fields(obj, pattern)
            emit("SNAPSHOT", record)

        with torch.inference_mode():
            snapshot(0, None)
            for step in range(1, math.ceil(10.0 / dt) + 1):
                actions = policy(obs)
                if previous is not None:
                    delta_sum += (actions - previous).square().sum(dim=1).mean().item()
                    delta_count += 1
                previous = actions.clone()
                obs, _, dones, _ = env.step(actions)
                if torch.is_tensor(dones) and bool(dones.any().item()):
                    raise RuntimeError("Unexpected termination/reset flag during diagnostic")
                if step in samples:
                    snapshot(step, previous)
                    delta_sum, delta_count = 0.0, 0
        norm_after = normalization_buffers(module)
        emit("NORMALIZATION_CHECK", {"pose": pose, "checked": list(norm_before),
             "verified": bool(norm_before),
             "changed": [name for name in norm_before if name not in norm_after
                         or not torch.equal(norm_before[name], norm_after[name])]})
        print(f"DIAG POSE_COMPLETE {pose}", flush=True)
    finally:
        if env is not None:
            env.close()
        elif callable(get(raw, "close")):
            raw.close()


def main():
    if not CKPT.is_file():
        raise FileNotFoundError(CKPT)
    emit("DIAGNOSTIC", {"version": 2, "task": TASK, "checkpoint": str(CKPT.resolve()),
         "notes": ["No training or checkpoint writes", "32 environments per pose; seed 42",
                   "Fields keep native names; no assumed torque saturation limit",
                   "joint_pos_target can precede actuator delay; ctrl is not relabelled as torque",
                   "Named-body contact measurement is not connected to policy observations",
                   "Adds actual nested BAM motor law/parameters and TorchArray decoding",
                   "Sampling is at policy-step boundaries, not every physics substep"]})
    versions = {}
    for package in ("mjlab", "torch", "mujoco", "mujoco-warp", "rsl-rl-lib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    emit("VERSIONS", versions)
    configure_torch_backends()
    for pose, key in (("face_down", "face_down_prob"), ("face_up", "face_up_prob")):
        print(f"DIAG START {pose}", flush=True)
        evaluate(pose, key)
    print("DIAG COMPLETE", flush=True)


if __name__ == "__main__":
    main()

MICRODUCK_PY

  printf 'Diagnostic started: face_down / face_up, 32 environments each.\n'
  printf 'Report path: %s/report.txt\n' "$microduck_probe_dir"
  printf 'Simulator startup/compilation can take longer than the simulated 10 seconds.\n'

  if uv run --no-sync python -u "$microduck_probe_dir/probe.py" > "$microduck_probe_dir/report.txt" 2>&1; then
    microduck_probe_status=0
  else
    microduck_probe_status=$?
  fi

  grep '^DIAG ' "$microduck_probe_dir/report.txt" || true
  printf 'Exit code: %s\n' "$microduck_probe_status"
  printf 'Attach this file: %s/report.txt\n' "$microduck_probe_dir"

  if [ "$microduck_probe_status" -ne 0 ]; then
    tail -n 25 "$microduck_probe_dir/report.txt"
  fi
  exit "$microduck_probe_status"
)
