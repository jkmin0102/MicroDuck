#!/usr/bin/env bash
# Read two saved initial snapshots; no GPU, evaluation rerun, training, or guard change.
# Run with bash, or paste this complete block into a Bash terminal.
(
  set -u
  set -o pipefail
  microduck_pairdiff_project="${MICRODUCK_PROJECT_DIR:-$HOME/microduck_ws/microduck_rl}"
  if ! cd "$microduck_pairdiff_project"; then
    printf 'Project directory not found: %s\n' "$microduck_pairdiff_project" >&2
    exit 1
  fi
  if ! command -v uv >/dev/null 2>&1; then
    printf 'uv was not found in this terminal.\n' >&2
    exit 1
  fi
  microduck_pairdiff_run="logs/standup_compare/2026-10-26_14-28-43_three_models_100x3_8L4vId37"
  for microduck_pairdiff_input in manifest.json eval_compare.py \
    original__sitting/initial.json original__sitting/initial.npz \
    baseline15__sitting/initial.json baseline15__sitting/initial.npz
  do
    if [ ! -f "$microduck_pairdiff_run/$microduck_pairdiff_input" ]; then
      printf 'Saved input not found: %s/%s/%s\n' "$PWD" "$microduck_pairdiff_run" "$microduck_pairdiff_input" >&2
      exit 1
    fi
  done
  mkdir -p "$PWD/logs/standup_pairing_diff" || exit 1
  microduck_pairdiff_stamp="$(date +%Y-%m-%d_%H-%M-%S)"
  microduck_pairdiff_out="$(mktemp -d "$PWD/logs/standup_pairing_diff/${microduck_pairdiff_stamp}_sitting_friction_XXXXXXXX")" || exit 1
  cat > "$microduck_pairdiff_out/inspect_pairing.py" <<'MICRODUCK_PAIRDIFF_PY'
"""CPU-only analysis of the two initial snapshots saved by compare_eval_v1.

No project imports, environment construction, policy inference, or training.
This reports measured differences; it does not change the evaluation guard.
"""

import ast
import csv
import hashlib
import json
import sys
import traceback
from pathlib import Path

RUN = "logs/standup_compare/2026-10-26_14-28-43_three_models_100x3_8L4vId37"
FIELD = "sim.model.dof_frictionloss"
V1_SCRIPT_SHA = "fdd944a4940e26e6f721a88e6f76adc1ff1c1596cd0fa9dab7ada6179ac6469f"
JOINT_NAMES = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
               "neck_pitch", "head_pitch", "head_yaw", "head_roll", "right_hip_yaw",
               "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
ABS_THRESHOLDS = (0.0, 1e-12, 1e-10, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
DERIVED_V1 = {"actor_obs_raw", *("robot.data." + name for name in
               ("root_link_pos_w", "root_link_quat_w", "root_link_lin_vel_w", "root_link_ang_vel_w",
                "joint_pos", "joint_vel", "joint_pos_biased", "default_joint_pos"))}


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


def ulp_distances(a, b):
    """Monotonic IEEE bit ordering; numerically equal signed zeros have distance 0."""
    import numpy as np

    if a.shape != b.shape or a.dtype != b.dtype or a.dtype.kind != "f" or a.dtype.itemsize not in (4, 8):
        return None, None
    native = np.dtype("f" + str(a.dtype.itemsize))
    uint = np.dtype("u" + str(a.dtype.itemsize))
    sign = np.array(1 << (8 * a.dtype.itemsize - 1), dtype=uint)

    def key(value):
        bits = value.astype(native, copy=False).view(uint)
        return np.where((bits & sign) != 0, ~bits, bits ^ sign).astype(np.uint64)

    ka, kb = key(a), key(b)
    distance = np.maximum(ka, kb) - np.minimum(ka, kb)
    distance = np.where(a == b, np.uint64(0), distance)
    valid = np.isfinite(a) & np.isfinite(b)
    return distance, valid


def numeric_stats(a, b):
    import numpy as np

    result = {"original_shape": list(a.shape), "baseline_shape": list(b.shape),
              "original_dtype": str(a.dtype), "baseline_dtype": str(b.dtype),
              "compatible": a.shape == b.shape and a.dtype == b.dtype}
    if not result["compatible"]:
        return result
    result.update({"elements": int(a.size), "bit_exact": a.tobytes() == b.tobytes(),
                   "numeric_equal": bool(np.array_equal(a, b))})
    if a.dtype.kind not in "biuf":
        result["numeric_analysis_unavailable"] = "non-real-numeric dtype"
        return result
    x, y = a.astype(np.float64), b.astype(np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    difference = np.abs(x[finite] - y[finite])
    denominator = np.maximum(np.abs(x[finite]), np.abs(y[finite]))
    relative = np.divide(difference, denominator, out=np.zeros_like(difference), where=denominator != 0)
    result.update({"numeric_mismatch_count": int(np.count_nonzero(a != b)),
                   "original_nonfinite_count": int(np.count_nonzero(~np.isfinite(x))),
                   "baseline_nonfinite_count": int(np.count_nonzero(~np.isfinite(y))),
                   "original_nonzero_count": int(np.count_nonzero(a)),
                   "baseline_nonzero_count": int(np.count_nonzero(b)),
                   "original_negative_count": int(np.count_nonzero(x < 0)),
                   "baseline_negative_count": int(np.count_nonzero(y < 0)),
                   "original_min": float(x[np.isfinite(x)].min()) if np.isfinite(x).any() else None,
                   "original_max": float(x[np.isfinite(x)].max()) if np.isfinite(x).any() else None,
                   "baseline_min": float(y[np.isfinite(y)].min()) if np.isfinite(y).any() else None,
                   "baseline_max": float(y[np.isfinite(y)].max()) if np.isfinite(y).any() else None,
                   "max_abs_diff": float(difference.max()) if difference.size else None,
                   "max_symmetric_relative_diff": float(relative.max()) if relative.size else None,
                   "count_abs_diff_gt": {str(limit): int(np.count_nonzero(difference > limit))
                                         for limit in ABS_THRESHOLDS},
                   "all_finite_within_atol_1e_minus_6": bool(finite.all() and (difference <= 1e-6).all())})
    ulp, valid = ulp_distances(a, b)
    result["max_ulp_distance"] = int(ulp[valid].max()) if ulp is not None and valid.any() else None
    if ulp is not None:
        result["ulp_mismatch_count_le"] = {str(limit): int(np.count_nonzero(valid & (a != b) & (ulp <= limit)))
                                           for limit in (1, 2, 4, 8, 16, 64)}
    return result


def dof_label(index, mapping_available):
    if not mapping_available:
        return "unmapped_dof_" + str(index)
    return "free_root_dof_" + str(index) if index < 6 else JOINT_NAMES[index - 6]


def collect_source(project, out, tracked):
    """Read just two relevant local functions as text; importing mdp would run patches."""
    path = project / "src/mjlab_microduck/tasks/mdp.py"
    tracked[str(path)] = sha256(path)
    text = path.read_text(encoding="utf-8")
    lines, tree = text.splitlines(), ast.parse(text)
    wanted = ("expand_bam_friction_fields", "randomize_bam_friction")
    excerpts = []
    for name in wanted:
        nodes = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name == name]
        for node in nodes:
            start = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
            excerpts.append({"name": name, "file": str(path), "line_start": start, "line_end": node.end_lineno,
                             "code": "\n".join(lines[start - 1:node.end_lineno])})
    with (out / "sources.txt").open("x", encoding="utf-8") as stream:
        for item in excerpts:
            stream.write(f"{item['file']}:{item['line_start']}-{item['line_end']} {item['name']}\n")
            stream.write(item["code"] + "\n\n")
    return {"file": str(path), "sha256": tracked[str(path)],
            "collected": [item["name"] for item in excerpts],
            "missing": [name for name in wanted if not any(item["name"] == name for item in excerpts)],
            "output": str(out / "sources.txt")}


def main():
    import numpy as np

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python standup_pairing_diff_v1.py NEW_OUTPUT_DIR")
    project = Path.cwd().resolve()
    run, out = (project / RUN).resolve(strict=True), Path(sys.argv[1]).expanduser().resolve(strict=True)
    if not out.is_dir() or out == run or run in out.parents:
        raise ValueError("Use a separate newly created output directory")
    with (out / "report.txt").open("x", encoding="utf-8") as report:
        def emit(stage, data):
            line = "PAIRDIFF " + stage + " " + json.dumps(data, ensure_ascii=False, allow_nan=False)
            print(line, flush=True)
            report.write(line + "\n")
            report.flush()

        try:
            tracked, arrays, metadata = {}, {}, {}
            for name in ("manifest.json", "eval_compare.py"):
                tracked[str(run / name)] = sha256(run / name)
            manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            for label in ("original", "baseline15"):
                case = run / (label + "__sitting")
                for name in ("initial.json", "initial.npz"):
                    tracked[str(case / name)] = sha256(case / name)
                metadata[label] = json.loads((case / "initial.json").read_text(encoding="utf-8"))
                with np.load(case / "initial.npz", allow_pickle=False) as saved:
                    arrays[label] = {name: saved[name].copy() for name in saved.files}
            emit("INPUTS", {"run": str(run), "models": ["original", "baseline15"], "pose": "sitting",
                 "file_sha256": tracked, "installed_eval_matches_manifest":
                 tracked[str(run / "eval_compare.py")] == manifest["script_sha256"],
                 "manifest_matches_known_v1_script": manifest["script_sha256"] == V1_SCRIPT_SHA,
                 "relative_difference": "abs(original-baseline)/max(abs(original),abs(baseline)); both zero => 0",
                 "ulp_definition": "Finite float32/float64 IEEE bit-order distance; numeric equality, including signed zero, => 0",
                 "note": "Descriptive measurements only. No tolerance decision, evaluation rerun, or guard change."})
            metadata_errors = []
            for label, saved in arrays.items():
                recorded = metadata[label]["fields"]
                if set(saved) != set(recorded):
                    metadata_errors.append(label + ":field_names")
                for name, value in saved.items():
                    actual = {"shape": list(value.shape), "dtype": str(value.dtype),
                              "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
                    if actual != recorded.get(name):
                        metadata_errors.append(label + ":" + name)
            common = sorted(set(arrays["original"]) & set(arrays["baseline15"]))
            details = {name: numeric_stats(arrays["original"][name], arrays["baseline15"][name]) for name in common}
            write_json(out / "field_comparison.json", details)
            emit("FIELDS", {"original_field_count": len(arrays["original"]), "baseline_field_count": len(arrays["baseline15"]),
                 "field_names_equal": set(arrays["original"]) == set(arrays["baseline15"]),
                 "saved_metadata_errors": metadata_errors,
                 "config_equal": metadata["original"]["config"] == metadata["baseline15"]["config"],
                 "optional_availability_equal": metadata["original"]["unavailable_optional_fields"] ==
                                                metadata["baseline15"]["unavailable_optional_fields"],
                 "bit_exact_count": sum(item.get("bit_exact", False) for item in details.values()),
                 "numeric_equal_count": sum(item.get("numeric_equal", False) for item in details.values()),
                 "not_bit_exact_fields": [name for name, item in details.items() if not item.get("bit_exact", False)],
                 "numeric_difference_fields": [name for name, item in details.items() if not item.get("numeric_equal", False)],
                 "v1_derived_numeric_differences_within_atol_1e_minus_6": [name for name, item in details.items() if name in DERIVED_V1
                    and not item.get("numeric_equal", False) and item.get("all_finite_within_atol_1e_minus_6", False)]})
            related = [name for name in common if name.startswith("actuator[") or name in
                       ("rng_cpu", "rng_cuda", "sim.model.dof_damping", "sim.data.qpos", "sim.data.qvel", "actor_obs_raw")]
            emit("RELATED_FIELDS", {name: {key: details[name].get(key) for key in
                 ("original_shape", "bit_exact", "numeric_equal", "max_abs_diff", "original_min", "original_max",
                  "baseline_min", "baseline_max")} for name in related})
            for name, item in details.items():
                if not item.get("numeric_equal", False):
                    emit("DIFFERING_FIELD", {"field": name, **item})
            if FIELD not in details or not details[FIELD]["compatible"]:
                raise ValueError("Saved dof_frictionloss arrays are missing or have different shape/dtype; see FIELDS")
            a, b = arrays["original"][FIELD], arrays["baseline15"][FIELD]
            if a.ndim != 2:
                raise ValueError("Expected the recorded two-dimensional dof_frictionloss layout")
            mapping_available = (a.shape[1] == 20 and arrays["original"]["sim.data.qvel"].shape[-1] == 20
                                 and arrays["original"]["robot.data.joint_pos"].shape[-1] == 14)
            emit("DOF_MAPPING", {"recorded_layout_shapes_match": mapping_available,
                 "basis": "Previously uploaded v2 ENTITY_INDEXING/MODEL_ARRAYS: free_joint_v_adr=0..5, joint_v_adr=6..19",
                 "labels_source": "Previously recorded ROBOT_NAMES; this diagnostic does not construct a model",
                 "joint_names_in_recorded_order": list(JOINT_NAMES)})
            if mapping_available:
                emit("DOF_GROUPS", {"free_root_0_to_5": numeric_stats(a[:, :6], b[:, :6]),
                                    "joints_6_to_19": numeric_stats(a[:, 6:], b[:, 6:])})
            by_dof = []
            for dof in range(a.shape[1]):
                item = numeric_stats(a[:, dof], b[:, dof])
                by_dof.append({"dof": dof, "recorded_label": dof_label(dof, mapping_available),
                               **{key: item.get(key) for key in ("numeric_mismatch_count", "max_abs_diff",
                                   "max_symmetric_relative_diff", "max_ulp_distance")}})
            emit("BY_DOF", by_dof)
            ulp, valid = ulp_distances(a, b)
            rows = []
            for env_index, dof in np.argwhere(a != b):
                x, y = float(a[env_index, dof]), float(b[env_index, dof])
                finite = bool(np.isfinite(x) and np.isfinite(y))
                delta = y - x if finite else None
                relative = abs(delta) / max(abs(x), abs(y)) if finite and max(abs(x), abs(y)) > 0 else (0.0 if finite else None)
                rows.append({"env_index_zero_based": int(env_index), "trial": int(env_index) + 1,
                             "dof": int(dof), "recorded_label": dof_label(int(dof), mapping_available),
                             "original": x if np.isfinite(x) else str(x), "baseline15": y if np.isfinite(y) else str(y),
                             "baseline_minus_original": delta, "abs_diff": abs(delta) if finite else None,
                             "symmetric_relative_diff": relative,
                             "ulp_distance": int(ulp[env_index, dof]) if ulp is not None and valid[env_index, dof] else None})
            columns = ("env_index_zero_based", "trial", "dof", "recorded_label", "original", "baseline15",
                       "baseline_minus_original", "abs_diff", "symmetric_relative_diff", "ulp_distance")
            with (out / "friction_differences.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            emit("MISMATCH_EXAMPLES", {"total": len(rows), "affected_env_count": len({row["trial"] for row in rows}),
                 "first_10_in_array_order": rows[:10],
                 "largest_10_by_abs_diff": sorted(rows, key=lambda row: row["abs_diff"] if row["abs_diff"] is not None else -1,
                                                   reverse=True)[:10]})
            try:
                source = collect_source(project, out, tracked)
                source["matches_run_recorded_mdp_hash"] = source["sha256"] == manifest["source_file_sha256"].get(
                    "src/mjlab_microduck/tasks/mdp.py")
                emit("SOURCE_EXCERPTS", source)
            except (OSError, SyntaxError) as exc:
                emit("SOURCE_UNAVAILABLE", {"reason": repr(exc), "array_analysis_completed": True})
            changed = [path for path, digest in tracked.items() if sha256(path) != digest]
            if changed:
                raise RuntimeError("Read input files changed during diagnosis: " + ", ".join(changed))
            emit("COMPLETE", {"input_files_unchanged": True, "snapshot_metadata_verified": not metadata_errors,
                 "report": str(out / "report.txt"), "all_field_details": str(out / "field_comparison.json"),
                 "all_friction_differences": str(out / "friction_differences.csv"),
                 "conclusion": "Measured differences recorded; no evaluation-validity decision or guard modification made."})
        except BaseException as exc:
            emit("ERROR", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
MICRODUCK_PAIRDIFF_PY
  printf 'Read-only snapshot diagnosis output: %s\n' "$microduck_pairdiff_out"
  env CUDA_VISIBLE_DEVICES="" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    uv run --no-sync python -u "$microduck_pairdiff_out/inspect_pairing.py" "$microduck_pairdiff_out" 2>&1 \
    | tee "$microduck_pairdiff_out/full.log"
  microduck_pairdiff_status=("${PIPESTATUS[@]}")
  microduck_pairdiff_exit="${microduck_pairdiff_status[0]}"
  if [ "$microduck_pairdiff_exit" -eq 0 ] && [ "${microduck_pairdiff_status[1]}" -ne 0 ]; then
    microduck_pairdiff_exit=1
  fi
  printf '\nReport to attach: %s/report.txt\n' "$microduck_pairdiff_out"
  printf 'All friction differences: %s/friction_differences.csv\n' "$microduck_pairdiff_out"
  printf 'Full console log: %s/full.log\n' "$microduck_pairdiff_out"
  exit "$microduck_pairdiff_exit"
)
