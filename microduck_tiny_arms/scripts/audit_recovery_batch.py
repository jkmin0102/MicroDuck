"""Compare 1 vs N worlds with the same saved state and same action sequence.

This controlled physics check freezes future motor-delay draws. It does not
claim that noisy closed-loop policies have identical trajectories across batches.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import gc
import torch

from collect_recovery_failures import build, write_json
from recovery_snapshot import restore, combine, physics_health


def run(args, snapshot, n, actions=None):
    env, policy = build(args, n)
    try:
        env.reset()
        restore(env.unwrapped, policy, combine([snapshot] * n))
        for a in env.unwrapped.scene["robot"].actuators:
            b = a._delay_buffer
            if b is not None:
                b.min_lag = b.max_lag = int(b.current_lags[0])
                b.hold_prob = 0.
        positions, velocities, tape = [], [], []
        with torch.no_grad():
            for step in range(args.steps):
                action = policy(env.get_observations()) if actions is None else actions[step].to(env.device).expand(n, -1)
                _, _, done, _ = env.step(action)
                assert not done.any()
                physics_health(env.unwrapped)
                positions.append(env.unwrapped.sim.data.qpos.cpu().clone())
                velocities.append(env.unwrapped.sim.data.qvel.cpu().clone())
                tape.append(action[:1].cpu().clone())
        return torch.stack(positions), torch.stack(velocities), tape
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--steps", type=int, default=50)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((a.snapshot.parent.parent / "manifest.json").read_text())
    args = SimpleNamespace(output=a.output, seed=1234, steps=a.steps,
                           walk_checkpoint=Path(manifest["checkpoints"]["walk"]["path"]),
                           recovery_checkpoint=Path(manifest["checkpoints"]["recovery"]["path"]))
    state = torch.load(a.snapshot, map_location="cpu", weights_only=True)["entry_snapshot"]
    q1, v1, tape = run(args, state, 1)
    gc.collect()
    torch.cuda.empty_cache()
    qr, vr, _ = run(args, state, 1, tape)
    gc.collect()
    torch.cuda.empty_cache()
    qn, vn, _ = run(args, state, a.num_envs, tape)
    dq, dv = float((qn - q1).abs().max()), float((vn - v1).abs().max())
    report = {"worlds": [1, a.num_envs], "steps": a.steps, "simulation_seconds": a.steps * state["layout"]["step_dt"],
              "max_abs_qpos_difference": dq, "max_abs_qvel_difference": dv,
              "first_step_max_abs_qpos_difference": float((qn[0] - q1[0]).abs().max()),
              "repeated_single_max_abs_qpos_difference": float((qr - q1).abs().max()),
              "repeated_single_max_abs_qvel_difference": float((vr - v1).abs().max()),
              "within_batch_max_abs_qpos_spread": float((qn - qn[:, :1]).abs().max()),
              "qpos_tolerance": .005, "qvel_tolerance": .1, "within_tolerance": dq <= .005 and dv <= .1,
              "fixed_action_sequence": True, "future_motor_delay_fixed": True,
              "limitation": "One saved falling state, short controlled physics check; not a general equivalence proof."}
    torch.save({"single_qpos": q1, "repeat_single_qpos": qr, "batch_qpos": qn, "actions": tape}, a.output / "comparison.pt")
    write_json(a.output / "results.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
