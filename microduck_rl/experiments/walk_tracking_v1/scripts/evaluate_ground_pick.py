"""Reproducible GroundPick inference battery; no training or automatic resets."""
import argparse
import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-GroundPick-Flat-MicroDuck"


def summarize(a, dt, period):
    """Report components separately, with an explicit provisional success rule."""
    steps_per_cycle = round(period / dt)
    summaries, rows = [], []
    for cycle in range(len(a["mouth_z"]) // steps_per_cycle):
        start = cycle * steps_per_cycle
        # State after the action at phase p; tolerate one control tick at boundaries.
        approach = slice(start, start + round(.425 * steps_per_cycle))
        hold = slice(start + round(.375 * steps_per_cycle),
                     start + round(.425 * steps_per_cycle))
        rest = slice(start + steps_per_cycle - round(.5 / dt), start + steps_per_cycle)
        whole = slice(start, start + steps_per_cycle)
        min_z = a["mouth_z"][approach].min(0)
        held_z = a["mouth_z"][hold].mean(0)
        held_angle = a["mouth_down_angle_deg"][hold].mean(0)
        returned = ((a["root_z"][rest] >= .10) & (a["tilt_deg"][rest] <= 20)).all(0)
        fallen = a["fell_over"][whole].any(0)
        impact = a["head_force_n"][whole].max(0)
        safe = (~fallen) & (impact <= 1.)
        reached = (min_z <= .03) & (min_z >= -.002)
        success = reached & returned & safe
        pct = lambda x: float(np.mean(x) * 100)
        summaries.append({
            "cycle": cycle + 1, "trials": len(min_z),
            "reach_2cm_pct": pct(min_z <= .02), "reach_3cm_pct": pct(min_z <= .03),
            "reach_5cm_pct": pct(min_z <= .05),
            "minimum_mouth_height_m_p10_p50_p90": np.quantile(min_z, [.1, .5, .9]).tolist(),
            "hold_mouth_height_m_mean": float(held_z.mean()),
            "hold_mouth_down_angle_deg_mean": float(held_angle.mean()),
            "returned_held_0_5s_pct": pct(returned), "fell_over_pct": pct(fallen),
            "head_force_above_1n_pct": pct(impact > 1.),
            "peak_head_force_n_p50_p90_max": [float(np.median(impact)), float(np.quantile(impact, .9)), float(impact.max())],
            "both_feet_contact_fraction": float(a["both_feet"][whole].mean()),
            "rest_height_m_mean": float(a["root_z"][rest].mean()),
            "rest_tilt_deg_mean": float(a["tilt_deg"][rest].mean()),
            "rest_joint_speed_rms_mean": float(a["joint_speed_rms"][rest].mean()),
            "success_reach_return_no_fall_no_impact_pct": pct(success),
        })
        for i in range(len(min_z)):
            rows.append({"cycle": cycle + 1, "env": i, "minimum_mouth_height_m": float(min_z[i]),
                         "hold_mouth_height_m": float(held_z[i]),
                         "hold_mouth_down_angle_deg": float(held_angle[i]),
                         "returned": bool(returned[i]), "fell_over": bool(fallen[i]),
                         "peak_head_force_n": float(impact[i]), "success": bool(success[i])})
    return summaries, rows


def run(args, condition, counter):
    cfg = load_env_cfg(TASK, play=False)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.auto_reset = False
    fall_cfg = cfg.terminations["fell_over"]
    cfg.terminations = {}
    cfg.commands["twist"].randomize_phase = False
    if condition == "no_push":
        cfg.events = {k: v for k, v in cfg.events.items() if v is None or v.mode != "interval"}
    # Pin the saved curriculum before even the wrapper's initial reset.
    for term in cfg.curriculum.values():
        for key, stages in term.params.items():
            if isinstance(stages, list) and stages and all(isinstance(s, dict) and "step" in s for s in stages):
                applicable = [s for s in stages if counter > s["step"]]
                term.params[key] = [{**(applicable[-1] if applicable else stages[0]), "step": -1}]
    cfg.viewer.width, cfg.viewer.height = 640, 480
    cfg.viewer.distance = .65
    cfg.viewer.elevation = -15.
    cfg.viewer.azimuth = 130.
    cfg.viewer.lookat = (0., 0., 0.)
    cfg.viewer.max_extra_envs = 0
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array" if args.video else None)
    agent = load_rl_cfg(TASK)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    writer = None
    folder = args.output / condition
    folder.mkdir()
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), device="cuda:0")
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
        policy = runner.get_inference_policy(device="cuda:0")
        norm_before = {k: v.clone() for k, v in runner.alg.actor.state_dict().items() if "normalizer" in k}
        raw.common_step_counter = counter
        obs, _ = env.reset()
        assert obs["actor"].shape == (args.num_envs, 61)
        robot = raw.scene["robot"]
        mouth_id = int(robot.find_sites(["mouth_tip"])[0][0])
        dt, period = raw.step_dt, cfg.commands["twist"].period
        if args.video:
            writer = imageio.get_writer(folder / "env_000.mp4", fps=round(1 / (2 * dt)), quality=8)
        arrays = {name: [] for name in ("mouth_z", "mouth_down_angle_deg", "root_z", "tilt_deg",
                  "head_force_n", "both_feet", "joint_speed_rms", "fell_over", "phase", "qpos", "qvel")}
        reward_sums = torch.zeros(len(raw.reward_manager.active_terms), device=raw.device)
        positive_penalties = set()
        initial_qpos = raw.sim.data.qpos.cpu().numpy().copy()
        initial_qvel = raw.sim.data.qvel.cpu().numpy().copy()
        event_ranges = {name: raw.event_manager.get_term_cfg(name).params["ranges"]
                        for name in ("randomize_com", "randomize_head_com")}
        for step in range(round(args.cycles * period / dt)):
            action = policy(obs)
            assert torch.isfinite(action).all(), "Nonfinite action"
            obs, _, done, _ = env.step(action)
            assert not done.any() and torch.all(raw.episode_length_buf == step + 1), "Unexpected reset"
            assert torch.isfinite(raw.sim.data.qpos).all() and torch.isfinite(raw.sim.data.qvel).all()
            assert torch.isfinite(obs["actor"]).all()
            q = robot.data.site_quat_w[:, mouth_id]
            alignment = (-2 * (q[:, 1] * q[:, 3] - q[:, 0] * q[:, 2])).clamp(-1, 1)
            feet = raw.scene.sensors["feet_ground_contact"].data.found
            head = raw.scene.sensors["head_impact_contact"].data.force
            values = {
                "mouth_z": robot.data.site_pos_w[:, mouth_id, 2],
                "mouth_down_angle_deg": torch.rad2deg(torch.acos(alignment)),
                "root_z": robot.data.root_link_pos_w[:, 2],
                "tilt_deg": torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))),
                "head_force_n": head.sum(1).norm(dim=-1),
                "both_feet": (feet.reshape(args.num_envs, -1) > 0).all(-1),
                "joint_speed_rms": robot.data.joint_vel.square().mean(-1).sqrt(),
                "fell_over": fall_cfg.func(raw, **fall_cfg.params),
                "phase": raw.command_manager.get_term("twist")._gp_phase,
                "qpos": raw.sim.data.qpos, "qvel": raw.sim.data.qvel,
            }
            for key, val in values.items():
                arrays[key].append(val.cpu().numpy().copy())
            weighted = raw.reward_manager._step_reward
            reward_sums += weighted.mean(0)
            for j, name in enumerate(raw.reward_manager.active_terms):
                if raw.reward_manager.get_term_cfg(name).weight < 0 and (weighted[:, j] > 1e-6).any():
                    positive_penalties.add(name)
            if writer is not None and step % 2 == 0:
                frame = raw.render()
                writer.append_data(frame)
                if step in [0, 74, 84, 124, 159, 194, 274, 359, 474, 559]:
                    imageio.imwrite(folder / f"frame_{step+1:04d}.png", frame)
            if (step + 1) % round(period / dt) == 0:
                print(f"PROGRESS {condition}: {(step+1)*dt:.1f}s / {args.cycles*period:.1f}s", flush=True)
        for k, v in norm_before.items():
            assert torch.equal(v, runner.alg.actor.state_dict()[k]), "Normalizer changed"
        a = {k: np.stack(v) for k, v in arrays.items()}
        np.savez_compressed(folder / "trajectories.npz", **a, initial_qpos=initial_qpos, initial_qvel=initial_qvel)
        summary, rows = summarize(a, dt, period)
        with (folder / "trials.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
        result = {"condition": condition, "cycles": summary, "physics_finite": True,
                  "normalizer_unchanged": True, "positive_penalty_terms": sorted(positive_penalties),
                  "event_ranges": event_ranges, "fall_params": fall_cfg.params,
                  "reward_rates": dict(zip(raw.reward_manager.active_terms, (reward_sums / len(a["mouth_z"])).tolist()))}
        (folder / "summary.json").write_text(json.dumps(result, indent=2, default=str))
        print("RESULT", json.dumps(result, default=str), flush=True)
        return result
    finally:
        if writer is not None:
            writer.close()
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--num-envs", type=int, default=100)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video", action="store_true")
    p.add_argument("--conditions", nargs="+", choices=["no_push", "training_push"], default=["no_push", "training_push"])
    args = p.parse_args()
    if args.num_envs < 1 or args.cycles < 1:
        p.error("num-envs and cycles must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    saved = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    counter = int(saved["infos"]["env_state"]["common_step_counter"])
    manifest = {"checkpoint": str(args.checkpoint.resolve()), "sha256": digest, "counter": counter,
                "task": TASK, "num_envs": args.num_envs, "cycles": args.cycles, "seed": args.seed,
                "conditions": args.conditions, "phase_start": 0, "auto_reset": False,
                "noise_and_dr": "training config at checkpoint curriculum; retained",
                "contact_sampling": "50 Hz net head-subtree force; substep peaks can be missed",
                "success_rule": "approach minimum mouth z in [-2mm,3cm], final 0.5s root z>=10cm and tilt<=20deg, no stock fall termination and no measured head force>1N",
                "video_world": 0, "note": "Success thresholds are diagnostic choices; cycles of a world are not independent trials."}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    with torch.inference_mode():
        results = {condition: run(args, condition, counter) for condition in args.conditions}
    assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == digest
    (args.output / "results.json").write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
