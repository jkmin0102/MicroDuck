"""Warm-start Tyranno running with a frozen source kept outside the run folder."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import torch
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.tasks.microduck_tyranno_run_env_cfg import TASK


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT.parent / "microduck_rl/baselines/walk_recovery_v1"


def configure_refinement(cfg, mode):
    """Adjust the weakest measured aspect after the initial run."""
    if mode == "stability":
        cfg.commands["twist"].rel_standing_envs = .25
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-.05, .05), "y": (-.04, .04)}
        cfg.curriculum["tyranno_speed"].params["stages"] = ((0, (.07, .43)),)
    elif mode == "lean":
        cfg.rewards["upright"].params["angle_deg"] = 8.
        cfg.rewards["upright"].weight = 2.7
    elif mode == "pace":
        cfg.rewards["track_linear_velocity"].weight = 5.4
        cfg.rewards["pose"].weight = .45
        cfg.rewards["body_ang_vel"].weight = -.035
    elif mode in ("flight", "flight_takeoff"):
        cfg.curriculum["alternating_flight_weight"].params["weight_stages"] = [{"step": 0, "weight": 4.2}]
        cfg.curriculum["tyranno_speed"].params["stages"] = ((0, (.20, .43)), (24_000, (.23, .49)))
        cfg.rewards["alternating_flight"].params["min_speed"] = .25
        cfg.rewards["air_time"].weight = .8
        if mode == "flight_takeoff":
            cfg.rewards["alternating_flight"].params["takeoff_bonus"] = .35
            cfg.curriculum["tyranno_speed"].params["stages"] = ((0, (.27, .58)),)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=4500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--refinement", choices=("stability", "lean", "pace", "flight", "flight_takeoff"))
    args = parser.parse_args()
    if min(args.num_envs, args.iterations, args.save_every) < 1:
        parser.error("Counts must be positive")
    source = args.resume or BASELINE / "walk.pt"
    digest = sha256(source.read_bytes()).hexdigest()
    baseline = json.loads((BASELINE / "manifest.json").read_text())
    if args.resume is None:
        assert digest == baseline["checkpoints"]["walk"]["sha256"]

    args.output.mkdir(parents=True, exist_ok=False)
    cfg, agent = load_env_cfg(TASK), load_rl_cfg(TASK)
    if args.refinement:
        if args.resume is None:
            parser.error("Refinement requires a trained checkpoint")
        configure_refinement(cfg, args.refinement)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = agent.seed = args.seed
    agent.max_iterations, agent.save_interval = args.iterations, args.save_every
    dump_yaml(args.output / "params/env.yaml", asdict(cfg))
    dump_yaml(args.output / "params/agent.yaml", asdict(agent))
    (args.output / "manifest.json").write_text(json.dumps({
        "task": TASK, "seed": args.seed, "envs": args.num_envs, "iterations": args.iterations,
        "source": str(source.resolve()), "source_sha256": digest,
        "initialization": "resume" if args.resume else "actor and its normalizer; fresh critic and optimizer",
        "refinement": args.refinement,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "sources": {str(file.relative_to(ROOT)): sha256(file.read_bytes()).hexdigest() for file in (
            Path(__file__).resolve(), ROOT / "src/mjlab_microduck/tasks/microduck_tyranno_run_env_cfg.py",
            ROOT / "src/mjlab_microduck/tasks/mdp.py", ROOT / "src/mjlab_microduck/robot/tyranno.py",
            ROOT / "src/mjlab_microduck/robot/spiral_tail.py", ROOT / "src/mjlab_microduck/robot/tyranno_appearance.py",
            ROOT / "hardware/tiny_arms_v1/spiral_tail_design.json",
        )},
    }, indent=2))
    configure_torch_backends()
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cuda:0"), clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), str(args.output), device=env.device)
        if args.resume is not None:
            runner.load(str(source), map_location=env.device)
            runner.current_learning_iteration += 1
        else:
            runner.load(str(source), load_cfg={"actor": True}, strict=True, map_location=env.device)
            env.unwrapped.common_step_counter = 0
            # Retain the learned mean and reduce exploratory joint kicks
            # while adapting to the added arm, tail and head contacts.
            with torch.no_grad():
                runner.alg.actor.distribution.std_param.mul_(.45)
        env.reset()
        assert env.get_observations()["actor"].shape == (args.num_envs, 61)
        assert env.unwrapped.action_manager.total_action_dim == 14
        start = env.unwrapped.common_step_counter
        print(f"Training starts at env step {start} using {args.num_envs} worlds", flush=True)
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        assert env.unwrapped.common_step_counter == start + args.iterations * agent.num_steps_per_env
        for model in (runner.alg.actor, runner.alg.critic):
            assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        assert sha256(source.read_bytes()).hexdigest() == digest
        last = args.output / f"model_{runner.current_learning_iteration}.pt"
        assert last.is_file()
        (args.output / "complete.json").write_text(json.dumps({"checkpoint": str(last.resolve()),
                                                                 "iterations": args.iterations}, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
