"""Validate frozen recovery weights on held-out snapshots and retained skills."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import torch

from collect_recovery_failures import build, replay, write_json
from play_walk_recovery import WALK
from recovery_snapshot import sha256

FAILURE_TASK = "Mjlab-RecoveryFailure-Flat-MicroDuck"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--retention-envs", type=int, default=100)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--snapshots-only", action="store_true")
    args = p.parse_args()
    if min(args.num_envs, args.retention_envs, args.repeats) < 1:
        p.error("Counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = json.loads(args.dataset.read_text())
    assert set(dataset["train_ids"]).isdisjoint(dataset["validation_ids"])
    candidates = []
    for cid in dataset["validation_ids"]:
        entry = dataset["cases"][cid]
        path = Path(entry["path"])
        assert sha256(path) == entry["sha256"]
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for phase, key in (("stalled", "snapshot"), ("entry", "entry_snapshot")):
            for rep in range(args.repeats):
                candidates.append({"id": f"{cid}/{phase}/{rep}", "snapshot": saved[key]})
    run_args = SimpleNamespace(seed=args.seed, output=args.output, walk_checkpoint=WALK,
                              recovery_checkpoint=args.checkpoint, replay_seconds=10.)
    env, policy = build(run_args, args.num_envs)
    results = []
    try:
        with torch.no_grad():
            for start in range(0, len(candidates), args.num_envs):
                results.extend(replay(env, policy, candidates[start:start + args.num_envs], run_args))
    finally:
        env.close()
    # The PPO parent remains on the GPU while this evaluator runs. Release
    # replay worlds/models before starting the fixed-pose subprocesses.
    del env, policy
    gc.collect()
    torch.cuda.empty_cache()
    summaries = {}
    for phase in ("stalled", "entry"):
        rows = [r for r in results if f"/{phase}/" in r["id"]]
        summaries[phase] = {"trials": len(rows),
                            "ever_stood_pct": sum(r["ever_stood"] for r in rows) / len(rows) * 100,
                            "final_standing_pct": sum(r["final_standing"] for r in rows) / len(rows) * 100}
    output = {"checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
              "dataset_sha256": sha256(args.dataset), "seed": args.seed, "snapshot_validation": summaries,
              "snapshot_results": results, "retention": {}}
    write_json(args.output / "results.json", output)
    if not args.snapshots_only:
        for label, task in (("original", "Mjlab-StandUp-Flat-MicroDuck"), ("connection_physics", FAILURE_TASK)):
            values = {}
            for suffix, extra in (("standard", []), ("flat_back", ["--poses", "face_up", "--face-up-roll-deg", "0"])):
                directory = args.output / f"{label}_{suffix}"
                command = [sys.executable, "-u", str(Path(__file__).with_name("diagnose_recovery.py")),
                           "--checkpoint", str(args.checkpoint), "--output", str(directory),
                           "--num-envs", str(args.retention_envs), "--seed", str(args.seed), "--task", task, *extra]
                with directory.with_suffix(".log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(os.environ, MICRODUCK_WARM_START="0"), check=True)
                measured = json.loads((directory / "results.json").read_text())
                if suffix == "flat_back":
                    values["flat_back"] = measured["face_up"]["final_held_pct"]
                else:
                    values.update({k: v["final_held_pct"] for k, v in measured.items()})
            output["retention"][label] = values
            write_json(args.output / "results.json", output)
    print("EVALUATED", json.dumps({"validation": summaries, "retention": output["retention"]}), flush=True)


if __name__ == "__main__":
    main()
