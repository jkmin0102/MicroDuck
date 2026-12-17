"""Unattended parallel fall trials, failure-state capture and policy restart tests.

Resets occur only between trials. A candidate is eight continuous simulated
seconds in RECOVER without standing. Each candidate is restarted automatically
with preserved physical conditions; future noise is resampled, not bit-exact.
"""
import argparse
import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

from play_walk_recovery import ROOT, TASK, WALK, RECOVERY, make_cfg, load_actor, ConnectedPolicy
from recovery_switch import RecoverySwitch, SwitchConfig
from recovery_snapshot import capture, combine, restore, physics_health, sha256


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def build(args, n):
    raw = ManagerBasedRlEnv(cfg=make_cfg(n, args.seed), device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=load_rl_cfg(TASK).clip_actions)
    try:
        policy = ConnectedPolicy(raw, load_actor(env, args.walk_checkpoint),
                                 load_actor(env, args.recovery_checkpoint), .2, args.output, SwitchConfig())
    except BaseException:
        env.close()
        raise
    return env, policy


def run_steps(env, policy, seconds):
    raw = env.unwrapped
    held = torch.zeros(raw.num_envs, device=raw.device)
    ever = torch.zeros(raw.num_envs, dtype=torch.bool, device=raw.device)
    max_contacts = max_constraints = 0
    for step in range(round(seconds / raw.step_dt)):
        _, _, done, _ = env.step(policy(env.get_observations()))
        assert not done.any() and torch.all(raw.episode_length_buf == step + 1), "Unexpected reset"
        contacts, constraints = physics_health(raw)
        max_contacts, max_constraints = max(max_contacts, contacts), max(max_constraints, constraints)
        height, tilt, _ = policy.state()
        held = torch.where((height >= .10) & (tilt <= 20), held + raw.step_dt, 0.)
        ever |= held >= 1. - 1e-5
    return {"ever_stood": ever.cpu().tolist(), "final_standing": (held >= 1. - 1e-5).cpu().tolist(),
            "final_mode": policy.switch.mode.cpu().tolist(), "height": height.cpu().tolist(),
            "tilt": tilt.cpu().tolist(), "max_contacts": max_contacts, "max_constraints": max_constraints}


def replay(env, policy, candidates, args):
    if not candidates:
        return []
    # Pad only to reuse the existing GPU world allocation. Padding is excluded
    # from statistics and never written as extra training examples.
    padded = candidates + [candidates[-1]] * (env.num_envs - len(candidates))
    # Replay overwrites startup-only randomization (battery, IMU bias, etc.).
    # An ordinary env.reset does not resample it. Restore the original worlds
    # afterwards so later collection rounds do not inherit duplicated failures.
    original = capture(env.unwrapped, policy, torch.arange(env.num_envs, device=env.device))
    try:
        env.reset()
        restore(env.unwrapped, policy, combine([c["snapshot"] for c in padded]))
        result = run_steps(env, policy, args.replay_seconds)
    finally:
        env.reset()
        restore(env.unwrapped, policy, original)
        restored = capture(env.unwrapped, policy, torch.arange(env.num_envs, device=env.device))
        for name, value in original["state"]["actuators"].items():
            for field, tensor in value.items():
                assert torch.equal(tensor, restored["state"]["actuators"][name][field])
        assert torch.equal(original["state"]["imu"], restored["state"]["imu"])
    return [{"id": c["id"], "initial_state_verified": True,
             "reproduced_failure": not result["ever_stood"][i],
             "ever_stood": result["ever_stood"][i], "final_standing": result["final_standing"][i],
             "final_height_m": result["height"][i], "final_tilt_deg": result["tilt"][i]}
            for i, c in enumerate(candidates)]


def collect(env, policy, args):
    raw, n = env.unwrapped, env.num_envs
    dt = raw.step_dt
    rng = np.random.default_rng(args.seed)
    all_trials, all_replays = [], []
    (args.output / "failures").mkdir()
    norm_before = [{k: v.clone() for k, v in actor.state_dict().items() if "normalizer" in k}
                   for actor in (policy.walk, policy.recovery)]
    for trial in range(args.rounds):
        wall_start = time.perf_counter()
        env.reset()
        policy.reset()
        policy.transitions.clear()
        # One no-push control per eight worlds. Direction and timing vary so
        # the data is not just repeated pushes at one gait phase.
        push_steps = np.rint(rng.uniform(4., 7., n) / dt).astype(int)
        direction = rng.choice([0., math.pi / 2, math.pi, -math.pi / 2], n)
        magnitude = rng.uniform(.8, 1.5, n)
        magnitude[np.arange(n) % 8 == 0] = 0.
        recovery_age = torch.zeros(n, device=raw.device)
        has_fallen = torch.zeros(n, dtype=torch.bool, device=raw.device)
        pre_push_fall = torch.zeros_like(has_fallen)
        pre_vsum = torch.zeros(n, device=raw.device)
        pre_count = torch.zeros_like(pre_vsum)
        push_at = torch.tensor(push_steps, device=raw.device)
        entry_states, candidates, saved_ids = {}, [], set()
        trajectory = []
        max_contacts = max_constraints = 0
        for step in range(round(args.seconds / dt)):
            for i in np.flatnonzero(push_steps == step):
                if magnitude[i]:
                    push_by_setting_velocity(raw, torch.tensor([i], device=raw.device),
                                             {"x": (float(magnitude[i] * np.cos(direction[i])),) * 2,
                                              "y": (float(magnitude[i] * np.sin(direction[i])),) * 2})
            if np.any(push_steps == step):
                raw.sim.forward()
            before = policy.switch.mode.clone()
            _, _, done, _ = env.step(policy(env.get_observations()))
            assert not done.any() and torch.all(raw.episode_length_buf == step + 1), "Unexpected reset"
            contacts, constraints = physics_health(raw)
            max_contacts, max_constraints = max(max_contacts, contacts), max(max_constraints, constraints)
            recovering = policy.switch.mode == RecoverySwitch.RECOVER
            has_fallen |= recovering
            pre_push_fall |= recovering & (step < push_at)
            recovery_age = torch.where(recovering, recovery_age + dt, 0.)
            for i in ((before != RecoverySwitch.RECOVER) & recovering).nonzero().flatten().tolist():
                entry_states[i] = capture(raw, policy, [i])
            height, tilt, _ = policy.state()
            velocity = raw.scene["robot"].data.root_link_lin_vel_b[:, 0]
            before_push = (step < push_at) & (step >= push_at - round(2 / dt))
            pre_vsum += torch.where(before_push, velocity, 0.)
            pre_count += before_push
            timed_out = (recovery_age >= args.failure_after - 1e-5) & ((height < .10) | (tilt > 20))
            for i in timed_out.nonzero().flatten().tolist():
                if i in saved_ids:
                    continue
                saved_ids.add(i)
                cid = f"round_{trial:03d}_env_{i:03d}"
                snapshot = capture(raw, policy, [i])
                meta = {"id": cid, "round": trial, "env": i, "time_s": (step + 1) * dt,
                        "push_at_s": float(push_steps[i] * dt), "kick_m_s": float(magnitude[i]),
                        "direction_rad": float(direction[i]), "height_m": float(height[i]),
                        "tilt_deg": float(tilt[i]), "recovery_age_s": float(recovery_age[i]),
                        "pre_push_fall": bool(pre_push_fall[i]), "pre_push_mean_vx": float(pre_vsum[i] / pre_count[i].clamp_min(1)),
                        "replay_contract": "physical state and controller buffers restored; fresh future noise, no bit-exact claim"}
                path = args.output / "failures" / f"{cid}.pt"
                torch.save({"snapshot": snapshot, "entry_snapshot": entry_states[i], "metadata": meta}, path)
                write_json(path.with_suffix(".json"), meta)
                candidates.append({"id": cid, "snapshot": snapshot})
            if step % 10 == 0:
                trajectory.append(torch.stack((height, tilt, velocity, policy.switch.mode.float()), dim=1).cpu().numpy())
        # Numeric health failures abort before this batch is admitted to the index.
        rows = [{"round": trial, "env": i, "control": not bool(magnitude[i]),
                 "push_at_s": float(push_steps[i] * dt), "kick_m_s": float(magnitude[i]),
                 "direction_rad": float(direction[i]), "entered_recovery": bool(has_fallen[i]),
                 "pre_push_fall": bool(pre_push_fall[i]), "pre_push_mean_vx": float(pre_vsum[i] / pre_count[i].clamp_min(1)),
                 "failure_saved": i in saved_ids, "final_mode": RecoverySwitch.NAMES[int(policy.switch.mode[i])],
                 "final_height_m": float(height[i]), "final_tilt_deg": float(tilt[i])} for i in range(n)]
        write_json(args.output / f"round_{trial:03d}.json", {"trials": rows, "max_contacts": max_contacts,
                   "max_constraints": max_constraints, "wall_seconds": time.perf_counter() - wall_start,
                   "simulation_seconds_per_world": args.seconds})
        np.savez_compressed(args.output / f"round_{trial:03d}_trajectory.npz", states=np.asarray(trajectory),
                            columns=np.array(["height_m", "tilt_deg", "vx_body", "mode"]), sample_dt=dt * 10)
        reruns = replay(env, policy, candidates, args)
        all_trials.extend(rows)
        all_replays.extend(reruns)
        write_json(args.output / "index.json", {"trials": all_trials, "replays": all_replays,
                   "rounds_complete": trial + 1, "training": False})
        print(f"ROUND {trial + 1}/{args.rounds}: {len(candidates)} candidates, "
              f"{sum(r['reproduced_failure'] for r in reruns)} failures reproduced", flush=True)
    for actor, norm in zip((policy.walk, policy.recovery), norm_before):
        assert all(torch.equal(v, actor.state_dict()[k]) for k, v in norm.items())
    write_json(args.output / "complete.json", {"trials": len(all_trials), "candidates": len(all_replays),
               "reproduced_failures": sum(r["reproduced_failure"] for r in all_replays),
               "normalizers_unchanged": True, "training": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=25.)
    parser.add_argument("--failure-after", type=float, default=8.)
    parser.add_argument("--replay-seconds", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--walk-checkpoint", type=Path, default=WALK)
    parser.add_argument("--recovery-checkpoint", type=Path, default=RECOVERY)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay", type=Path, help="Restart one saved failure, with num-envs independent repetitions")
    args = parser.parse_args()
    if not 1 <= args.num_envs <= 256 or args.rounds < 1 or args.failure_after <= 0 or args.replay_seconds < 1:
        parser.error("Invalid trial count or duration")
    if args.seconds < 7. + args.failure_after + 1:
        parser.error("seconds must allow the last push plus failure-after and a one-second margin")
    args.output = args.output or ROOT / "logs/recovery_failures" / datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    env, policy = build(args, args.num_envs)
    try:
        manifest = {"task": TASK, "seed": args.seed, "num_envs": args.num_envs, "rounds": args.rounds,
                    "physics_dt": env.unwrapped.physics_dt, "control_dt": env.unwrapped.step_dt,
                    "seconds": args.seconds, "failure_after": args.failure_after,
                    "replay_seconds": args.replay_seconds, "switch": asdict(SwitchConfig()),
                    "training": False, "resets": "between trials only", "video": False,
                    "checkpoints": {name: {"path": str(p.resolve()), "sha256": sha256(p)} for name, p in
                                    (("walk", args.walk_checkpoint), ("recovery", args.recovery_checkpoint))},
                    "scripts": {p.name: sha256(p) for p in [Path(__file__), Path(__file__).with_name("recovery_snapshot.py"),
                               Path(__file__).with_name("play_walk_recovery.py"), Path(__file__).with_name("recovery_switch.py")]}}
        write_json(args.output / "manifest.json", manifest)
        with torch.no_grad():
            if args.replay:
                saved = torch.load(args.replay, weights_only=True, map_location="cpu")
                source_manifest = json.loads((args.replay.parent.parent / "manifest.json").read_text())
                assert manifest["checkpoints"] == source_manifest["checkpoints"], "Policy provenance mismatch"
                candidates = [{"id": f"{saved['metadata']['id']}_repeat_{i}", "snapshot": saved["snapshot"]}
                              for i in range(args.num_envs)]
                result = replay(env, policy, candidates, args)
                write_json(args.output / "replay.json", result)
                print("REPLAY", json.dumps(result), flush=True)
            else:
                collect(env, policy, args)
    except BaseException as exc:
        write_json(args.output / "incomplete.json", {"error": repr(exc),
                   "note": "Only rounds in index.json are accepted; other samples are provisional."})
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
