"""Bounded, local-only recovery experiment with explicit checkpoint provenance."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from recovery_schedule import scheduled_runner
from supine_curriculum import SupineProgress, STAGES


TASK = "Mjlab-RecoveryDiscovery-Flat-MicroDuck"
SUPINE_TASK = "Mjlab-RecoverySupine-Flat-MicroDuck"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=(TASK, SUPINE_TASK), default=TASK)
    init = parser.add_mutually_exclusive_group(required=True)
    init.add_argument("--checkpoint", type=Path)
    init.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=0,
                        help="Evaluate every N completed updates; 0 disables evaluation.")
    parser.add_argument("--eval-envs", type=int, default=100)
    parser.add_argument("--eval-seed", type=int, default=42)
    args = parser.parse_args()
    if args.updates < 1 or args.num_envs < 1:
        parser.error("updates and num-envs must be positive")
    if args.save_every < 1 or args.eval_every < 0 or args.eval_envs < 1:
        parser.error("save-every/eval-envs must be positive and eval-every nonnegative")
    if args.resume and args.from_scratch:
        parser.error("--resume requires --checkpoint")
    if args.task == SUPINE_TASK and (args.from_scratch or not args.eval_every):
        parser.error("Supine recovery requires --checkpoint and a positive --eval-every")
    progress = SupineProgress() if args.task == SUPINE_TASK else None
    if progress is not None and args.resume:
        state_path = args.checkpoint.with_suffix(".curriculum.json")
        if not state_path.is_file():
            parser.error(f"Supine resume requires curriculum state: {state_path}")
        progress = SupineProgress(**json.loads(state_path.read_text())["progress"])
        if not 0 <= progress.stage < len(STAGES):
            parser.error("Invalid saved supine stage")
    source_hash = saved = None
    if args.checkpoint is not None:
        source_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    cfg, agent = load_env_cfg(args.task), load_rl_cfg(args.task)
    if progress is not None:
        progress.apply(cfg.events["set_ground_state"].params)
    lr = (float(saved["optimizer_state_dict"]["param_groups"][0]["lr"])
          if saved is not None else agent.algorithm.learning_rate)
    cfg.seed = agent.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    agent.logger, agent.upload_model = "tensorboard", False
    agent.max_iterations = args.updates
    agent.algorithm.learning_rate = lr
    # The scheduled runner filters these calls before saving/exporting, so
    # callbacks occur at exactly update 1000 (iteration 999), not 1001.
    agent.save_interval = 1
    agent.run_name = args.output.name
    dump_yaml(args.output / "params" / "env.yaml", asdict(cfg))
    dump_yaml(args.output / "params" / "agent.yaml", asdict(agent))
    sources = [Path(__file__), Path(__file__).with_name("recovery_schedule.py"),
               Path(__file__).with_name("supine_curriculum.py"),
               Path(__file__).with_name("diagnose_recovery.py"),
               Path("src/mjlab_microduck/tasks/microduck_recovery_env_cfg.py"),
               Path("src/mjlab_microduck/tasks/microduck_supine_env_cfg.py"),
               Path("src/mjlab_microduck/tasks/mdp.py")]
    for source in sources:
        (args.output / source.name).write_bytes(source.read_bytes())
    manifest = {"task": args.task, "source": str(args.checkpoint.resolve()) if saved is not None else None,
                "source_sha256": source_hash, "source_iteration": saved["iter"] if saved is not None else None,
                "source_counter": saved["infos"]["env_state"]["common_step_counter"] if saved is not None else None,
                "initialization": "scratch" if args.from_scratch else "checkpoint",
                "save_every": args.save_every, "eval_every": args.eval_every,
                "eval_envs": args.eval_envs, "eval_seed": args.eval_seed,
                "resume": args.resume, "updates": args.updates, "num_envs": args.num_envs,
                "seed": args.seed, "learning_rate": lr,
                "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (args.output / "experiment.json").write_text(json.dumps(manifest, indent=2))

    def persist_progress(checkpoint, completed):
        if progress is None:
            return
        name = "baseline.curriculum.json" if completed == 0 else Path(checkpoint).with_suffix(".curriculum.json").name
        state = {"progress": progress.to_dict(), "checkpoint": str(Path(checkpoint).resolve()),
                 "completed_update": completed, "applies_on_next_reset": True}
        (args.output / name).write_text(json.dumps(state, indent=2))
        (args.output / "curriculum_state.json").write_text(json.dumps(state, indent=2))
        (args.output / "best_checkpoint.json").write_text(json.dumps({
            "checkpoint": progress.best_checkpoint, "score": progress.best_score,
            "score_order": ["flat_back_held", "original_face_up_held", "face_down_held", "sitting_held", "standing_held"]}, indent=2))

    def evaluate(checkpoint, completed):
        folder = args.output / "evaluations" / f"update_{completed:05d}"
        folder.parent.mkdir(parents=True, exist_ok=True)
        print(f"EVALUATING update {completed}: {folder}", flush=True)
        child_env = dict(os.environ, MICRODUCK_WARM_START="0")

        def run_evaluation(destination, extra=()):
            command = [sys.executable, "-u", str(Path(__file__).with_name("diagnose_recovery.py")),
                       "--checkpoint", str(checkpoint), "--output", str(destination),
                       "--num-envs", str(args.eval_envs), "--seed", str(args.eval_seed), *extra]
            with destination.with_suffix(".log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=child_env, check=True)
            return json.loads((destination / "results.json").read_text())

        results = run_evaluation(folder)
        summary = args.output / "evaluation_summary.csv"
        new_file = not summary.exists()
        with summary.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["update", "checkpoint", "pose", "trials",
                                    "success_pct", "final_held_pct", "final_height_m", "final_tilt_deg"])
            if new_file:
                writer.writeheader()
            for pose, result in results.items():
                writer.writerow({"update": completed, "checkpoint": str(checkpoint), "pose": pose,
                                 **{k: result[k] for k in writer.fieldnames if k in result}})
        print("EVALUATED", completed, {p: round(r["success_pct"], 2) for p, r in results.items()}, flush=True)
        if progress is not None:
            angle = progress.angle
            flat = run_evaluation(folder.with_name(folder.name + "_flat_back"),
                                  ("--poses", "face_up", "--face-up-roll-deg", "0"))
            boundary = flat if angle == 0 else run_evaluation(
                folder.with_name(folder.name + "_boundary"),
                ("--poses", "face_up", "--face-up-roll-deg", str(angle)))
            decision = progress.observe(results, flat, boundary, str(Path(checkpoint).resolve()))
            progress.apply(env.unwrapped.event_manager.get_term_cfg("set_ground_state").params)
            persist_progress(checkpoint, completed)
            record = {"update": completed, "checkpoint": str(checkpoint),
                      "trained_angle_deg": angle, "boundary_held_pct": boundary["face_up"]["final_held_pct"],
                      **decision}
            with (args.output / "supine_progress.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            print("SUPINE", json.dumps(record), flush=True)
            if decision["stop"]:
                (args.output / "stopped.json").write_text(json.dumps(record, indent=2))
                raise RuntimeError("Retention thresholds failed twice; stopped. See best_checkpoint.json.")

    start_update = int(saved["iter"]) + 1 if args.resume else 0
    runner_cls = scheduled_runner(load_runner_cls(args.task), start_update=start_update,
                                 updates=args.updates, save_every=args.save_every,
                                 eval_every=args.eval_every, evaluate=evaluate,
                                 after_save=persist_progress)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"),
                            clip_actions=agent.clip_actions)
    try:
        runner = runner_cls(env, asdict(agent), str(args.output), device="cuda:0")
        old_warm = os.environ.get("MICRODUCK_WARM_START")
        os.environ["MICRODUCK_WARM_START"] = "0" if args.resume else "1"
        try:
            if saved is not None:
                runner.load(str(args.checkpoint), strict=True, map_location="cuda:0")
                if args.resume:
                    # rsl_rl saves the last completed iteration, but learn()
                    # starts inclusively at this field. Continue at the next one.
                    runner.current_learning_iteration += 1
        finally:
            if old_warm is None:
                os.environ.pop("MICRODUCK_WARM_START", None)
            else:
                os.environ["MICRODUCK_WARM_START"] = old_warm
        if not args.resume:
            assert runner.current_learning_iteration == env.unwrapped.common_step_counter == 0
        assert abs(runner.alg.learning_rate - lr) < 1e-12
        assert all(abs(g["lr"] - lr) < 1e-12 for g in runner.alg.optimizer.param_groups)
        env.reset()
        assert env.get_observations()["actor"].shape[-1] == 61
        start = int(env.unwrapped.common_step_counter)
        if progress is not None and not args.resume:
            # Establish the protected baseline and skip any already-solved
            # boundary before learning. This never writes to the source folder.
            evaluate(args.checkpoint, 0)
        runner.learn(num_learning_iterations=args.updates, init_at_random_ep_len=True)
        assert env.unwrapped.common_step_counter == start + args.updates * agent.num_steps_per_env
        for model in (runner.alg.actor, runner.alg.critic):
            assert all(torch.isfinite(p).all() for p in model.parameters())
        final = args.output / f"model_{runner.current_learning_iteration}.pt"
        assert final.is_file()
    finally:
        env.close()
    if saved is not None:
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == source_hash
    # Use the repository exporter, which bakes the observation normalizer in.
    from mjlab_microduck.export import run_export, ExportConfig
    exported = run_export(args.task, ExportConfig(checkpoint_file=str(final), num_envs=1,
                          device="cuda:0", onnx_file=str(args.output / "policy.onnx")))
    import onnxruntime as ort
    session = ort.InferenceSession(str(exported.onnx_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    assert len(inputs) == 1 and inputs[0].shape == [1, 61]
    actions = session.run(None, {inputs[0].name: np.zeros((1, 61), np.float32)})[0]
    assert actions.shape == (1, 14) and np.isfinite(actions).all()
    complete = {"checkpoint": str(final.resolve()), "iteration": runner.current_learning_iteration,
                "counter": start + args.updates * agent.num_steps_per_env,
                "source_unchanged": True if saved is not None else None,
                "initialization": "scratch" if args.from_scratch else "checkpoint",
                "finite_parameters": True,
                "onnx": str(exported.onnx_path), "onnx_shape": "[1,61] -> [1,14]"}
    (args.output / "complete.json").write_text(json.dumps(complete, indent=2))
    print("COMPLETE", json.dumps(complete), flush=True)


if __name__ == "__main__":
    main()
