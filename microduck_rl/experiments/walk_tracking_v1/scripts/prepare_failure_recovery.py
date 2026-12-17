"""Build a provenance-checked training bank and a world-grouped validation split."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_split(metadata, seed=20261104):
    worlds = sorted({m["env"] for m in metadata})
    if len(worlds) < 4:
        raise ValueError("Need at least four independent source worlds")
    rng = np.random.default_rng(seed)
    rng.shuffle(worlds)
    val_worlds = set(worlds[:max(1, round(len(worlds) * .25))])
    return ([m["id"] for m in metadata if m["env"] not in val_worlds],
            [m["id"] for m in metadata if m["env"] in val_worlds], sorted(val_worlds))


def prepare(source, output):
    complete = json.loads((source / "complete.json").read_text())
    index = json.loads((source / "index.json").read_text())
    assert complete["normalizers_unchanged"] and not (source / "incomplete.json").exists()
    samples = {}
    for row in index["replays"]:
        if not row["reproduced_failure"] or not row["initial_state_verified"]:
            continue
        path = source / "failures" / f"{row['id']}.pt"
        record = torch.load(path, weights_only=True, map_location="cpu")
        assert record["metadata"] == json.loads(path.with_suffix(".json").read_text())
        assert not record["metadata"]["pre_push_fall"]
        samples[row["id"]] = (path, record)
    train, val, val_worlds = grouped_split([v[1]["metadata"] for v in samples.values()])
    output.mkdir(parents=True, exist_ok=False)
    first = next(iter(samples.values()))[1]["snapshot"]["layout"]
    positions, velocities, case_ids, phases = [], [], [], []
    for cid in train:
        for key, phase in (("snapshot", "stalled"), ("entry_snapshot", "entry")):
            s = samples[cid][1][key]
            assert s["layout"] == first
            q, v = s["state"]["data"]["qpos"], s["state"]["data"]["qvel"]
            assert torch.isfinite(q).all() and torch.isfinite(v).all()
            positions.append(q); velocities.append(v); case_ids.append(cid); phases.append(phase)
    bank = {"schema": 1, "layout": first, "qpos": torch.cat(positions), "qvel": torch.cat(velocities),
            "case_ids": case_ids, "phases": phases, "split": "train",
            "contract": "Initial kinematics only; fresh training DR and history, not exact snapshot replay."}
    bank_path = output / "train_bank.pt"
    torch.save(bank, bank_path)
    manifest = {"schema": 1, "source": str(source.resolve()), "source_index_sha256": sha(source / "index.json"),
                "split_seed": 20261104, "split_unit": "source environment id (all rounds kept together)",
                "train_ids": train, "validation_ids": val, "validation_worlds": val_worlds,
                "train_bank": str(bank_path.resolve()), "train_bank_sha256": sha(bank_path),
                "cases": {k: {"path": str(p.resolve()), "sha256": sha(p), "metadata": r["metadata"]}
                          for k, (p, r) in samples.items()},
                "limitations": "Validation separates source worlds, not all similar poses; a fresh push test is still required."}
    (output / "dataset.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"train_cases": len(train), "validation_cases": len(val),
                      "training_states": len(case_ids), "validation_worlds": val_worlds,
                      "dataset": str(output / 'dataset.json')}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.source, a.output)
