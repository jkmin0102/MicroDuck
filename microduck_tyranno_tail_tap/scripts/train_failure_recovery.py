"""Warm-start recovery on real fall states; evaluate retention and held-out worlds."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from play_walk_recovery import ROOT, RECOVERY
from recovery_snapshot import sha256
from recovery_schedule import scheduled_runner
from failure_progress import FailureProgress

TASK = "Mjlab-RecoveryFailure-Flat-MicroDuck"
DATASET = ROOT / "logs/recovery_datasets/failure_recovery_v1/dataset.json"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=RECOVERY)
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=5000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--retention-envs", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true", help="At most 5 updates / 64 envs; skips costly checkpoint evaluations")
    a = p.parse_args()
    if min(a.updates, a.num_envs, a.save_every, a.eval_every, a.retention_envs) < 1:
        p.error("Counts must be positive")
    if a.smoke and (a.updates > 5 or a.num_envs > 64):
        p.error("Smoke mode is limited to 5 updates and 64 environments")
    dataset = json.loads(a.dataset.read_text())
    bank_path = Path(dataset["train_bank"])
    if sha256(bank_path) != dataset["train_bank_sha256"]:
        p.error("Training bank checksum mismatch")
    assert set(dataset["train_ids"]).isdisjoint(dataset["validation_ids"])
    assert {dataset['cases'][k]['metadata']['env'] for k in dataset['train_ids']}.isdisjoint(
        {dataset['cases'][k]['metadata']['env'] for k in dataset['validation_ids']})
    source_hash, dataset_hash = sha256(a.checkpoint), sha256(a.dataset)
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    progress = FailureProgress()
    if a.resume:
        state = json.loads(a.checkpoint.with_suffix(".failure.json").read_text())
        assert state["dataset_sha256"] == dataset_hash
        progress = FailureProgress(**state["progress"])
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "train_bank.pt").write_bytes(bank_path.read_bytes())
    (a.output / "dataset.json").write_bytes(a.dataset.read_bytes())
    configure_torch_backends()
    cfg, agent = load_env_cfg(TASK), load_rl_cfg(TASK)
    cfg.seed = agent.seed = a.seed
    cfg.scene.num_envs = a.num_envs
    cfg.events["failure_states"].params["bank_path"] = str((a.output / "train_bank.pt").resolve())
    lr = float(saved["optimizer_state_dict"]["param_groups"][0]["lr"])
    agent.algorithm.learning_rate = lr
    agent.logger, agent.upload_model, agent.save_interval = "tensorboard", False, 1
    agent.run_name, agent.max_iterations = a.output.name, a.updates
    dump_yaml(a.output / "params/env.yaml", asdict(cfg))
    dump_yaml(a.output / "params/agent.yaml", asdict(agent))
    sources = [Path(__file__), Path(__file__).with_name("evaluate_failure_recovery.py"),
               Path(__file__).with_name("failure_progress.py"), Path(__file__).with_name("recovery_snapshot.py"),
               Path(__file__).with_name("recovery_schedule.py"), Path(__file__).with_name("collect_recovery_failures.py"),
               Path(__file__).with_name("play_walk_recovery.py"), Path(__file__).with_name("recovery_switch.py"),
               Path(__file__).with_name("diagnose_recovery.py"),
               ROOT / "src/mjlab_microduck/tasks/mdp.py",
               ROOT / "src/mjlab_microduck/tasks/microduck_failure_env_cfg.py",
               ROOT / "src/mjlab_microduck/tasks/microduck_recovery_env_cfg.py"]
    (a.output / "sources").mkdir()
    for file in sources:
        (a.output / "sources" / file.name).write_bytes(file.read_bytes())
    write(a.output / "experiment.json", {"task": TASK, "source": str(a.checkpoint.resolve()),
          "source_sha256": source_hash, "dataset_sha256": dataset_hash, "seed": a.seed,
          "updates": a.updates, "num_envs": a.num_envs, "smoke": a.smoke, "resume": a.resume,
          "eval_every": a.eval_every, "source_learning_rate": lr,
          "train_cases": len(dataset["train_ids"]), "validation_cases": len(dataset["validation_ids"]),
          "source_hashes": {str(f): sha256(f) for f in sources}})

    def persist(checkpoint, completed):
        state = {"progress": asdict(progress), "dataset_sha256": dataset_hash, "completed_update": completed}
        filename = "baseline.failure.json" if completed == 0 else Path(checkpoint).with_suffix(".failure.json").name
        write(a.output / filename, state)
        write(a.output / "best_checkpoint.json", {"checkpoint": progress.best_checkpoint,
              "score": progress.best_score, "score_order": ["validation_stalled_final", "validation_entry_final"]})

    def evaluate(checkpoint, completed):
        folder = a.output / "evaluations" / f"update_{completed:05d}"
        folder.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_failure_recovery.py")),
                   "--checkpoint", str(checkpoint), "--dataset", str(a.output / "dataset.json"),
                   "--output", str(folder), "--retention-envs", str(a.retention_envs)]
        print(f"EVALUATING {completed}: {folder}", flush=True)
        with folder.with_suffix(".log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, MICRODUCK_WARM_START="0"), check=True)
        result = json.loads((folder / "results.json").read_text())
        decision = progress.observe(result, str(Path(checkpoint).resolve()), baseline=completed == 0)
        record = {"update": completed, "checkpoint": str(checkpoint), "retention": result["retention"], **decision}
        persist(checkpoint, completed)
        with (a.output / "progress.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print("EVALUATED", json.dumps(record), flush=True)
        if decision["stop"]:
            write(a.output / "stopped.json", record)
            raise RuntimeError("Retention regressed twice; preserving best checkpoint and stopping")

    start_update = int(saved["iter"]) + 1 if a.resume else 0
    runner_cls = scheduled_runner(load_runner_cls(TASK), start_update=start_update, updates=a.updates,
                                 save_every=a.save_every, eval_every=0 if a.smoke else a.eval_every,
                                 evaluate=evaluate, after_save=persist)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
    try:
        runner = runner_cls(env, asdict(agent), str(a.output), device="cuda:0")
        old = os.environ.get("MICRODUCK_WARM_START")
        os.environ["MICRODUCK_WARM_START"] = "0" if a.resume else "1"
        try:
            runner.load(str(a.checkpoint), strict=True, map_location="cuda:0")
        finally:
            if old is None:
                os.environ.pop("MICRODUCK_WARM_START", None)
            else:
                os.environ["MICRODUCK_WARM_START"] = old
        if a.resume:
            runner.current_learning_iteration += 1
        else:
            assert runner.current_learning_iteration == env.unwrapped.common_step_counter == 0
        assert abs(runner.alg.learning_rate - lr) < 1e-12
        env.reset()
        assert env.get_observations()["actor"].shape[-1] == 61
        start_counter = int(env.unwrapped.common_step_counter)
        if not a.smoke and not a.resume:
            evaluate(a.checkpoint, 0)
        runner.learn(num_learning_iterations=a.updates, init_at_random_ep_len=True)
        assert env.unwrapped.common_step_counter == start_counter + a.updates * agent.num_steps_per_env
        for model in (runner.alg.actor, runner.alg.critic):
            assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        final = a.output / f"model_{runner.current_learning_iteration}.pt"
        assert final.is_file()
    finally:
        env.close()
    assert sha256(a.checkpoint) == source_hash and sha256(a.dataset) == dataset_hash
    assert sha256(a.output / "train_bank.pt") == dataset["train_bank_sha256"]
    from mjlab_microduck.export import run_export, ExportConfig
    exported = run_export(TASK, ExportConfig(checkpoint_file=str(final), num_envs=1, device="cuda:0",
                                           onnx_file=str(a.output / "policy.onnx")))
    import onnxruntime as ort
    session = ort.InferenceSession(str(exported.onnx_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    assert inp.shape == [1, 61]
    action = session.run(None, {inp.name: np.zeros((1, 61), np.float32)})[0]
    assert action.shape == (1, 14) and np.isfinite(action).all()
    write(a.output / "complete.json", {"checkpoint": str(final.resolve()), "updates": a.updates,
          "smoke": a.smoke, "source_unchanged": True, "dataset_unchanged": True, "finite_state_dicts": True,
          "onnx": str(exported.onnx_path), "best_checkpoint": progress.best_checkpoint})
    print("COMPLETE", str(a.output), flush=True)


if __name__ == "__main__":
    main()
