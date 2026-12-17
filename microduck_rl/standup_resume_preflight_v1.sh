#!/usr/bin/env bash
# StandUp resume preflight v1. Read existing settings and checkpoint metadata.
# Safe to run as a file or paste as one complete block into a Bash terminal.
(
  set -u
  microduck_resume_project="${MICRODUCK_PROJECT_DIR:-$HOME/microduck_ws/microduck_rl}"
  if ! cd "$microduck_resume_project"; then
    printf 'Project directory not found: %s\n' "$microduck_resume_project" >&2
    exit 1
  fi
  if ! command -v uv >/dev/null 2>&1; then
    printf 'uv was not found in this terminal.\n' >&2
    exit 1
  fi
  microduck_resume_checkpoint="logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt"
  if [ ! -f "$microduck_resume_checkpoint" ]; then
    printf 'Checkpoint not found: %s/%s\n' "$PWD" "$microduck_resume_checkpoint" >&2
    exit 1
  fi
  mkdir -p "$PWD/logs/diagnostics" || exit 1
  microduck_resume_out="$(mktemp -d "$PWD/logs/diagnostics/standup_resume_preflight_XXXXXXXX")" || exit 1
  cat > "$microduck_resume_out/probe.py" <<'MICRODUCK_RESUME_PREFLIGHT_PY'
"""Read the installed resume recipe. Never construct an env/runner or train.

Only the caller's new report directory is written by the shell wrapper.
The checkpoint is the user's own previously trained and evaluated model.
"""

import dataclasses
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from importlib.metadata import entry_points, version

TASK = "Mjlab-StandUp-Flat-MicroDuck"
PROJECT = Path.cwd()
CKPT = PROJECT / "logs/rsl_rl/microduck_stand/2026-10-17_01-54-50_microduck_stand/model_4999.pt"
SEEN_SOURCE = set()
WARNINGS = []


def emit(label, value):
    print(label + " " + json.dumps(value, ensure_ascii=False, default=str), flush=True)


def short(value, depth=0):
    """Summarize metadata without dumping weights or optimizer tensor arrays."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return {"type": type(value).__name__, "shape": list(value.shape), "dtype": str(value.dtype)}
    if callable(value):
        return getattr(value, "__module__", "") + "." + getattr(value, "__qualname__", type(value).__name__)
    if depth >= 6:
        return {"type": type(value).__name__}
    if dataclasses.is_dataclass(value):
        return {f.name: short(getattr(value, f.name), depth + 1) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): short(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [short(v, depth + 1) for v in value]
    return str(value)


def warning(label, exc):
    item = {"label": label, "error": repr(exc)}
    WARNINGS.append(item)
    emit("UNAVAILABLE", item)


def source(label, obj, follow_original=True):
    """Read live methods first, including monkey-patched wrappers."""
    try:
        live = getattr(obj, "__func__", obj)
        live_code = getattr(live, "__code__", None)
        # inspect.getsourcelines(function) unwraps functools.wraps. A code object
        # retains the live wrapper, which is exactly what this check must read.
        source_target = live_code if inspect.iscode(live_code) else obj
        text, line = inspect.getsourcelines(source_target)
        filename = inspect.getsourcefile(source_target)
        key = (filename, line)
        if key not in SEEN_SOURCE:
            SEEN_SOURCE.add(key)
            emit("SOURCE", {"label": label, "file": filename, "line": line,
                            "module": getattr(obj, "__module__", None),
                            "qualname": getattr(obj, "__qualname__", None),
                            "code_filename": getattr(live_code, "co_filename", None),
                            "code": "".join(text)})
        if not follow_original:
            return
        candidates = []
        wrapped = getattr(live, "__wrapped__", None)
        if wrapped is not None:
            candidates.append(("__wrapped__", wrapped))
        for n, cell in enumerate(getattr(live, "__closure__", None) or ()):
            try:
                candidates.append(("closure_" + str(n), cell.cell_contents))
            except ValueError:
                pass
        for name, val in getattr(live, "__globals__", {}).items():
            if re.search(r"(orig|old|base|real).*(load|learn|save)|(load|learn|save).*(orig|old|base|real)", name, re.I):
                candidates.append((name, val))
        for name, val in candidates:
            if inspect.isfunction(val) or inspect.ismethod(val):
                source(label + ".original[" + name + "]", val, follow_original=False)
    except Exception as exc:
        warning(label, exc)


def windows(label, path, pattern, before=10, after=30):
    if not path.is_file():
        emit("FILE_ABSENT", {"label": label, "path": str(path)})
        return
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    ids = set()
    for i, line in enumerate(lines):
        if re.search(pattern, line, re.I):
            ids.update(range(max(0, i - before), min(len(lines), i + after + 1)))
    emit("FILE_EXCERPT", {"label": label, "file": str(path),
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "total_lines": len(lines),
                          "lines": [[i + 1, lines[i]] for i in sorted(ids)]})


def main():
    print("PREFLIGHT START version=1 mode=read_only", flush=True)
    if not CKPT.is_file():
        raise FileNotFoundError(str(CKPT))
    emit("CONTEXT", {"task": TASK, "project": str(PROJECT), "checkpoint": str(CKPT),
                     "MICRODUCK_WARM_START": os.environ.get("MICRODUCK_WARM_START", "<unset>"),
                     "python": sys.version.split()[0],
                     "notes": ["No environment or runner is constructed", "No training or checkpoint writes",
                               "No network or dependency synchronization requested", "Checkpoint tensors load on CPU"]})
    for package in ("mjlab", "rsl-rl-lib", "torch", "mujoco", "mujoco-warp", "bam"):
        try:
            emit("VERSION", {"package": package, "version": version(package)})
        except Exception as exc:
            warning("version:" + package, exc)
    git_env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    for args in (["rev-parse", "HEAD"], ["status", "--short", "--", "src/mjlab_microduck", "scripts", "pyproject.toml", "uv.lock"]):
        try:
            result = subprocess.run(["git", "-c", "core.fsmonitor=false", *args], cwd=PROJECT,
                                    env=git_env, text=True, capture_output=True, timeout=10)
            emit("GIT", {"args": args, "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
        except Exception as exc:
            warning("git", exc)

    # These are the same registry imports used successfully by the v2 probe.
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(TASK, play=False)
    agent_cfg = load_rl_cfg(TASK)
    runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
    emit("AGENT_CONFIG", short(agent_cfg))
    emit("ENVIRONMENT_CONFIG", {"play": False, "seed": env_cfg.seed,
                                "num_envs": env_cfg.scene.num_envs,
                                "decimation": getattr(env_cfg, "decimation", None),
                                "episode_length_s": getattr(env_cfg, "episode_length_s", None),
                                "observations": short(env_cfg.observations),
                                "initial_ground_state": short(env_cfg.events.get("set_ground_state"))})
    for name, term in env_cfg.rewards.items():
        emit("REWARD", {"name": name, "weight": term.weight, "func": short(term.func)})
    for name, term in env_cfg.curriculum.items():
        emit("CURRICULUM", {"name": name, "func": short(term.func), "params": short(term.params)})
        source("curriculum." + name, term.func, follow_original=False)

    emit("RUNNER_CLASS", {"class": runner_cls.__module__ + "." + runner_cls.__qualname__,
                          "mro": [c.__module__ + "." + c.__qualname__ for c in runner_cls.__mro__]})
    for cls in runner_cls.__mro__:
        if cls is object:
            continue
        for name in ("__init__", "load", "save", "learn", "_construct_algorithm"):
            if name in cls.__dict__:
                source(cls.__module__ + "." + cls.__qualname__ + "." + name, getattr(cls, name))
    try:
        algorithms = importlib.import_module("rsl_rl.algorithms")
        alg_cfg = agent_cfg.algorithm
        alg_name = alg_cfg.get("class_name") if isinstance(alg_cfg, dict) else getattr(alg_cfg, "class_name", None)
        algorithm_cls = None
        if isinstance(alg_name, str):
            if hasattr(algorithms, alg_name):
                algorithm_cls = getattr(algorithms, alg_name)
            elif ":" in alg_name:
                alg_module, alg_symbol = alg_name.split(":", 1)
                if alg_module.startswith(("rsl_rl.", "mjlab.", "mjlab_microduck.")):
                    algorithm_cls = getattr(importlib.import_module(alg_module), alg_symbol)
            elif "." in alg_name:
                alg_module, alg_symbol = alg_name.rsplit(".", 1)
                if alg_module.startswith(("rsl_rl.", "mjlab.", "mjlab_microduck.")):
                    algorithm_cls = getattr(importlib.import_module(alg_module), alg_symbol)
        emit("ALGORITHM_CLASS", {"configured": alg_name, "resolved_without_instantiation": short(algorithm_cls)})
        if algorithm_cls is not None:
            for name in ("__init__", "load", "save"):
                if hasattr(algorithm_cls, name):
                    source("algorithm." + name, getattr(algorithm_cls, name))
    except Exception as exc:
        warning("algorithm_sources", exc)
    for name in ("reset", "_reset_idx"):
        if hasattr(ManagerBasedRlEnv, name):
            source("ManagerBasedRlEnv." + name, getattr(ManagerBasedRlEnv, name))
    for name in ("__init__", "reset", "get_observations"):
        if hasattr(RslRlVecEnvWrapper, name):
            source("RslRlVecEnvWrapper." + name, getattr(RslRlVecEnvWrapper, name))
    try:
        from mjlab.managers import CurriculumManager
        source("CurriculumManager.compute", CurriculumManager.compute)
    except Exception as exc:
        warning("CurriculumManager.compute", exc)

    train_entries = list(entry_points(group="console_scripts", name="train"))
    emit("TRAIN_ENTRY_POINTS", [{"name": ep.name, "value": ep.value} for ep in train_entries])
    windows("train_launcher", PROJECT / ".venv/bin/train", r".", before=0, after=0)
    for ep in train_entries:
        module_name = ep.value.split(":", 1)[0].strip()
        if not module_name.startswith(("mjlab.", "mjlab_microduck.")):
            emit("ENTRY_NOT_IMPORTED", {"module": module_name})
            continue
        try:
            module = importlib.import_module(module_name)
            source("train_entry_module", module, follow_original=False)
            for name, obj in vars(module).items():
                if "checkpoint" in name.lower() and (inspect.isfunction(obj) or inspect.ismethod(obj)):
                    source("train_dependency." + name, obj)
        except Exception as exc:
            warning("train_entry:" + module_name, exc)
    windows("local_warm_start_patch", PROJECT / "src/mjlab_microduck/tasks/mdp.py",
            r"MICRODUCK_WARM_START|Patch\s*5|warm.start", before=16, after=45)
    windows("upright_setting", PROJECT / "src/mjlab_microduck/tasks/microduck_standup_env_cfg.py",
            r"upright_linear", before=6, after=12)

    # This is the user's own checkpoint, already used by their evaluation runs.
    ckpt = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError("Expected a checkpoint mapping, got " + type(ckpt).__name__)
    emit("CHECKPOINT_SUMMARY", {"bytes": CKPT.stat().st_size, "keys": list(ckpt),
                               "metadata": {k: short(v) for k, v in ckpt.items()
                                            if k in ("iter", "iteration", "current_learning_iteration", "common_step_counter", "infos")}})
    for name, value in ckpt.items():
        if not isinstance(value, dict):
            continue
        if "optimizer" in name.lower():
            steps = []
            for st in value.get("state", {}).values():
                step = st.get("step") if isinstance(st, dict) else None
                if torch.is_tensor(step) and step.numel() == 1:
                    steps.append(float(step.item()))
                elif isinstance(step, (int, float)):
                    steps.append(float(step))
            emit("OPTIMIZER_SUMMARY", {"key": name, "state_count": len(value.get("state", {})),
                                      "step_min": min(steps) if steps else None,
                                      "step_max": max(steps) if steps else None,
                                      "param_groups": [{k: short(v) for k, v in group.items() if k != "params"}
                                                       for group in value.get("param_groups", [])]})
        elif any(torch.is_tensor(v) for v in value.values()):
            norm_keys = [k for k in value if re.search(r"normaliz|running_mean|running_var", str(k), re.I)]
            emit("MODEL_STATE_SUMMARY", {"key": name, "entry_count": len(value),
                                         "first_keys": list(value)[:12],
                                         "normalizer_entries": {k: short(value[k]) for k in norm_keys}})
    del ckpt

    params = CKPT.parent / "params"
    emit("SAVED_CONFIG_FILES", {"directory": str(params), "files":
                               [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(params.glob("*")) if p.is_file()]})
    for path in sorted(params.glob("*")):
        if path.suffix.lower() in (".yaml", ".yml", ".json") and path.stat().st_size <= 512_000:
            windows("saved_config", path,
                    r"upright_linear|common_step_counter|num_steps_per_env|max_iterations|class_name|experiment_name|run_name|resume|load_run|load_checkpoint|ground_state_mix|learning_rate|seed:",
                    before=3, after=16)
    emit("PREFLIGHT_SUMMARY", {"warnings": WARNINGS, "checkpoint_read": True,
                               "environment_constructed": False, "runner_constructed": False,
                               "training_started": False})
    print("PREFLIGHT COMPLETE read_only=1 training_started=0", flush=True)


if __name__ == "__main__":
    main()

MICRODUCK_RESUME_PREFLIGHT_PY
  printf 'Reading installed resume settings and checkpoint metadata; no training.\n'
  printf 'Report path: %s/report.txt\n' "$microduck_resume_out"
  if CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -u "$microduck_resume_out/probe.py" > "$microduck_resume_out/report.txt" 2>&1; then
    microduck_resume_status=0
  else
    microduck_resume_status=$?
  fi
  grep '^PREFLIGHT ' "$microduck_resume_out/report.txt" || true
  printf 'Exit code: %s\n' "$microduck_resume_status"
  printf 'Attach this file: %s/report.txt\n' "$microduck_resume_out"
  if [ "$microduck_resume_status" -ne 0 ]; then
    tail -n 18 "$microduck_resume_out/report.txt"
  fi
  exit "$microduck_resume_status"
)
