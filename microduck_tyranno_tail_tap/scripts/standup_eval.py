#!/usr/bin/env python3
"""MicroDuck StandUp success-rate evaluation."""

import csv
import math
from dataclasses import asdict
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-StandUp-Flat-MicroDuck"
CHECKPOINT = Path(
    "logs/rsl_rl/microduck_stand/"
    "2026-10-17_01-54-50_microduck_stand/model_4999.pt"
)

NUM_ENVS = 100
MAX_TIME = 10.0
HOLD_TIME = 1.0
MIN_HEIGHT = 0.10
MAX_TILT_DEG = 20.0

POSES = {
    "sitting": "sitting_prob",
    "face_down": "face_down_prob",
    "face_up": "face_up_prob",
}


def evaluate_pose(pose_name, probability_key):
    device = "cuda:0"
    env_cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)

    env_cfg.scene.num_envs = NUM_ENVS
    env_cfg.auto_reset = False

    # Each experiment starts from exactly one selected pose family.
    params = env_cfg.events["set_ground_state"].params
    for key in ("sitting_prob", "face_down_prob",
                "face_up_prob", "standing_prob"):
        params[key] = float(key == probability_key)

    # Do not let training curricula change the pose distribution.
    env_cfg.curriculum = {}

    # Keep the trial running for the full evaluation window.
    env_cfg.terminations = {}

    # Avoid external pushes during the baseline measurement.
    env_cfg.events.pop("push_robot", None)

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(
        raw_env, clip_actions=agent_cfg.clip_actions
    )

    try:
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent_cfg), device=device)
        runner.load(
            str(CHECKPOINT),
            load_cfg={"actor": True},
            strict=True,
            map_location=device,
        )
        policy = runner.get_inference_policy(device=device)

        reset_result = env.reset()
        obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result

        robot = raw_env.scene["robot"]
        dt = float(raw_env.step_dt)
        steps = math.ceil(MAX_TIME / dt)
        hold_steps = math.ceil(HOLD_TIME / dt)

        consecutive = torch.zeros(
            NUM_ENVS, dtype=torch.long, device=device
        )
        success = torch.zeros(
            NUM_ENVS, dtype=torch.bool, device=device
        )
        recovery_time = torch.full(
            (NUM_ENVS,), float("nan"), device=device
        )
        final_height = torch.zeros(NUM_ENVS, device=device)
        final_tilt = torch.zeros(NUM_ENVS, device=device)

        with torch.inference_mode():
            for step in range(steps):
                actions = policy(obs)
                obs, _, _, _ = env.step(actions)

                height = robot.data.root_link_pos_w[:, 2]
                gravity = robot.data.projected_gravity_b

                tilt = torch.rad2deg(
                    torch.acos(
                        (-gravity[:, 2]).clamp(-1.0, 1.0)
                    )
                )

                upright = (
                    (height >= MIN_HEIGHT)
                    & (tilt <= MAX_TILT_DEG)
                )

                consecutive = torch.where(
                    upright, consecutive + 1,
                    torch.zeros_like(consecutive)
                )

                newly_successful = (
                    (consecutive >= hold_steps) & ~success
                )
                recovery_time[newly_successful] = (step + 1) * dt
                success |= newly_successful

                final_height = height.clone()
                final_tilt = tilt.clone()

        rows = []
        for i in range(NUM_ENVS):
            rows.append({
                "pose": pose_name,
                "trial": i + 1,
                "success": int(success[i].item()),
                "recovery_time_s": (
                    float(recovery_time[i].item())
                    if success[i].item() else ""
                ),
                "final_height_m": float(final_height[i].item()),
                "final_tilt_deg": float(final_tilt[i].item()),
            })

        return rows

    finally:
        env.close()


def main():
    configure_torch_backends()

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    results = []

    for pose_name, probability_key in POSES.items():
        print(f"\nEvaluating {pose_name}: {NUM_ENVS} trials", flush=True)
        rows = evaluate_pose(pose_name, probability_key)
        results.extend(rows)

        successful = [r for r in rows if r["success"]]
        rate = 100.0 * len(successful) / len(rows)

        mean_time = (
            sum(r["recovery_time_s"] for r in successful)
            / len(successful)
            if successful else float("nan")
        )

        print(
            f"{pose_name}: {len(successful)}/{len(rows)} "
            f"({rate:.1f}%), mean recovery time {mean_time:.2f}s",
            flush=True,
        )

    output = Path("logs/standup_eval_300.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    n_success = sum(r["success"] for r in results)
    print(f"\nTOTAL: {n_success}/{len(results)} "
          f"({100 * n_success / len(results):.1f}%)")
    print(f"CSV: {output}")


if __name__ == "__main__":
    main()
