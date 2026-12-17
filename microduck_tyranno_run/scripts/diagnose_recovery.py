"""Measure fixed-pose recovery with zero commands and no external pushes."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--task", default="Mjlab-StandUp-Flat-MicroDuck")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-counter", type=int, default=120000,
                        help="Freeze the evaluation curriculum stage across checkpoints.")
    parser.add_argument("--poses", nargs="+", choices=("standing", "sitting", "face_down", "face_up"),
                        default=("standing", "sitting", "face_down", "face_up"))
    parser.add_argument("--face-up-roll-deg", type=float,
                        help="Fixed absolute roll from supine: 0=flat back, 90=side, 180=prone. Both signs sampled.")
    args = parser.parse_args()
    if args.face_up_roll_deg is not None and not 0 <= args.face_up_roll_deg <= 180:
        parser.error("face-up-roll-deg must be in [0, 180]")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    counter = int(saved["infos"]["env_state"]["common_step_counter"])
    cfg = load_env_cfg(args.task, play=False)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.auto_reset = False
    cfg.terminations = {}
    # A fixed-pose diagnostic must not be overwritten by the training bank.
    if "failure_states" in cfg.events:
        cfg.events["failure_states"].params["probability"] = 0.
    cfg.events = {k: v for k, v in cfg.events.items() if v is None or v.mode != "interval"}
    # Keep reward/physics schedules at the checkpoint stage, but control the
    # spawn mixture and all commands explicitly for this diagnostic battery.
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items()
                      if k != "ground_state_mix" and "command_name" not in v.params
                      and v.params.get("event_name") in (None, *cfg.events)}
    twist = cfg.commands["twist"]
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        setattr(twist.ranges, name, (0., 0.))
    twist.heading_command = False
    twist.rel_standing_envs = 1.0
    for name in ("head_pose", "body_pose"):
        cmd = cfg.commands[name]
        cmd.ranges = tuple((0., 0.) for _ in cmd.ranges)
        cmd.zero_command_prob = 1.0
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    agent = load_rl_cfg(args.task)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(args.task)(env, asdict(agent), device="cuda:0")
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True,
                    map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        actor = runner.alg.actor
        norm_before = {k: v.clone() for k, v in actor.state_dict().items()
                       if "normalizer" in k}
        robot = raw.scene["robot"]
        all_results = {}
        for pose in args.poses:
            raw.common_step_counter = args.evaluation_counter
            params = raw.event_manager.get_term_cfg("set_ground_state").params
            for name in ("standing", "sitting", "face_down", "face_up"):
                params[name + "_prob"] = float(name == pose)
            if args.face_up_roll_deg is not None:
                angle = math.radians(args.face_up_roll_deg)
                params.update(face_up_roll_min=angle, face_up_roll_max=angle,
                              face_up_flat_prob=0.0)
            env.reset()
            obs = env.get_observations()
            assert obs["actor"].shape[-1] == 61
            initial = {"qpos": raw.sim.data.qpos.cpu().numpy().copy(),
                       "qvel": raw.sim.data.qvel.cpu().numpy().copy()}
            names = raw.reward_manager.active_terms
            rewards = torch.zeros(len(names), device=raw.device)
            last_rewards = torch.zeros_like(rewards)
            held = torch.zeros(args.num_envs, device=raw.device, dtype=torch.long)
            success = torch.zeros_like(held, dtype=torch.bool)
            first = torch.full((args.num_envs,), -1., device=raw.device)
            rows = []
            previous_action = None
            steps = round(args.seconds / raw.step_dt)
            with torch.no_grad():
                for step in range(steps):
                    for name in ("twist", "head_pose", "body_pose"):
                        assert torch.count_nonzero(raw.command_manager.get_command(name)) == 0
                    action = policy(obs)
                    assert torch.isfinite(action).all()
                    obs, _, done, _ = env.step(action)
                    assert not done.any()
                    assert torch.isfinite(raw.sim.data.qpos).all()
                    height = robot.data.root_link_pos_w[:, 2]
                    tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)))
                    upright = (height >= .10) & (tilt <= 20)
                    held = torch.where(upright, held + 1, 0)
                    reached = held >= round(1 / raw.step_dt)
                    first[reached & ~success] = (step + 1) * raw.step_dt
                    success |= reached
                    rate = raw.reward_manager._step_reward.mean(0)
                    rewards += rate
                    if step >= steps - round(2 / raw.step_dt):
                        last_rewards += rate
                    if step % 10 == 0:
                        rows.append({"time_s": (step + 1) * raw.step_dt,
                                     "height_m": height.mean().item(), "tilt_deg": tilt.mean().item(),
                                     "joint_speed_rms": robot.data.joint_vel.square().mean().sqrt().item(),
                                     "action_change_rms": 0. if previous_action is None else
                                     (action - previous_action).square().mean().sqrt().item(),
                                     "success_pct": success.float().mean().item() * 100})
                    previous_action = action.clone()
            for k, value in norm_before.items():
                assert torch.equal(value, actor.state_dict()[k]), k
            np.savez_compressed(args.output / f"{pose}_states.npz", **initial,
                                final_qpos=raw.sim.data.qpos.cpu().numpy(),
                                final_qvel=raw.sim.data.qvel.cpu().numpy(),
                                success=success.cpu().numpy(), first_held_s=first.cpu().numpy())
            with (args.output / f"{pose}_trajectory.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            result = {"trials": args.num_envs, "success_pct": success.float().mean().item() * 100,
                      "final_held_pct": reached.float().mean().item() * 100,
                      "final_height_m": height.mean().item(), "final_tilt_deg": tilt.mean().item(),
                      "final_joint_speed_rms": robot.data.joint_vel.square().mean().sqrt().item(),
                      "reward_rate_mean": dict(zip(names, (rewards / steps).tolist())),
                      "reward_rate_last_2s": dict(zip(names, (last_rewards / round(2 / raw.step_dt)).tolist())),
                      "reward_weights": {k: raw.reward_manager.get_term_cfg(k).weight for k in names}}
            all_results[pose] = result
            (args.output / "results.json").write_text(json.dumps(all_results, indent=2))
            print("RESULT", pose, json.dumps({k: v for k, v in result.items() if not isinstance(v, dict)}), flush=True)
        metadata = {"checkpoint": str(args.checkpoint.resolve()), "counter": counter,
                    "evaluation_counter": args.evaluation_counter,
                    "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    "seed": args.seed, "task": args.task, "seconds": args.seconds,
                    "poses": args.poses, "face_up_roll_deg": args.face_up_roll_deg,
                    "commands": "all zero", "external_pushes": False,
                    "normalization_frozen": True, "success": "height >= .10m, tilt <=20deg for 1s"}
        (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
