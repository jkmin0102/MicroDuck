"""Evaluate a forward run, stand, and stop with the same frozen actor."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl import exporter_utils
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.tasks.microduck_tyranno_run_env_cfg import TASK
from train_tyranno_run import BASELINE


SETTLE, RAMP, RUN_END, END = 2., .6, 7., 9.
SENSORS = ("tyranno_head_floor", "arm_floor", "tail_floor")


def alternating_flights(feet, min_samples=1, max_samples=4):
    """Count landings on the other foot after a short unsupported interval."""
    sides = feet[..., 0].astype(int) + feet[..., 1] * 2
    last = np.zeros(feet.shape[1], dtype=int)
    flight = np.zeros_like(last)
    count = np.zeros_like(last)
    for side in sides:
        support = (side == 1) | (side == 2)
        count += support & (last + side == 3) & (last != 0) & (flight >= min_samples) & (flight <= max_samples)
        last = np.where(support, side, last)
        flight = np.where(side == 0, flight + 1, 0)
    return count


def alternate_step_rate(feet, dt):
    """Count sustained single-support changes, ignoring contact chatter."""
    rates = []
    sides = feet[..., 0].astype(int) + 2 * feet[..., 1]
    for world in sides.T:
        boundaries = np.r_[0, np.flatnonzero(np.diff(world)) + 1, len(world)]
        stance = world[boundaries[:-1]]
        sustained = (np.diff(boundaries) * dt >= .025) & ((stance == 1) | (stance == 2))
        rates.append(np.count_nonzero(np.diff(stance[sustained])) / (len(world) * dt))
    return float(np.median(rates))


def summarize(trace, speeds, batch, dt, substep_feet, physics_dt):
    sample = slice(round((SETTLE + RAMP + .4) / dt), round(RUN_END / dt))
    final = slice(round((END - .5) / dt), round(END / dt))
    rest = slice(round(.8 / dt), round(SETTLE / dt))
    flight_window = slice(round((SETTLE + RAMP + .4) / physics_dt), round(RUN_END / physics_dt))
    report = {}
    for i, speed in enumerate(speeds):
        worlds = slice(i * batch, (i + 1) * batch)
        raw = trace[:, worlds]
        run = raw[sample]
        contacts = raw[..., 7:10] > 0
        stable = (raw[..., 1] >= .075) & (raw[..., 2] <= 35.) & ~contacts.any(-1)
        stopped = stable[final].all(0) & (np.abs(raw[final, :, 0]).mean(0) <= .05)
        flights = alternating_flights(run[..., 5:7] > 0)
        ground_support = substep_feet[flight_window, worlds]
        flight_at_physics_rate = alternating_flights(
            ground_support, min_samples=round(.010 / physics_dt),
            max_samples=round(.08 / physics_dt),
        )
        report[f"{speed:.2f}"] = dict(
            trials=batch, stable_worlds=int(stable.all(0).sum()), resumed_stand=int(stopped.sum()),
            initial_standing_tilt_degrees=float(np.median(raw[rest, :, 2])),
            initial_standing_max_tilt_degrees=float(raw[rest, :, 2].max()),
            median_forward_m_s=float(np.median(run[..., 0].mean(0))),
            median_lateral_m_s=float(np.median(np.abs(run[..., 4].mean(0)))),
            median_forward_lean_degrees=float(np.median(run[..., 3].mean(0))),
            speed_above_025_worlds=int((run[..., 0].mean(0) >= .25).sum()),
            head_arm_tail_contact_worlds=contacts.any(0).sum(0).tolist(),
            alternate_flight_landings_median=float(np.median(flights)),
            worlds_with_at_least_two_flight_landings=int((flights >= 2).sum()),
            alternate_flight_landings_physics_rate_median=float(np.median(flight_at_physics_rate)),
            worlds_with_at_least_two_flight_landings_physics_rate=int((flight_at_physics_rate >= 2).sum()),
            median_alternate_steps_per_second=alternate_step_rate(ground_support, physics_dt),
            single_support_fraction=float((ground_support.sum(-1) == 1).mean()),
            airborne_fraction_physics_rate=float((ground_support.sum(-1) == 0).mean()),
            unsupported_sample_fraction=float((run[..., 5:7].sum(-1) == 0).mean()),
            peak_foot_force_n_p95=float(np.quantile(run[..., 10], .95)),
        )
    return report


@torch.inference_mode()
def evaluate(args):
    cfg, agent = load_env_cfg(TASK, play=True), load_rl_cfg(TASK)
    cfg.scene.num_envs = args.worlds * len(args.speeds)
    cfg.seed = args.seed
    cfg.terminations = {}
    cfg.auto_reset = False
    cfg.rewards = {}
    cfg.events = {name: event for name, event in cfg.events.items() if event is None or event.mode != "interval"}
    cfg.viewer.width, cfg.viewer.height = 960, 720
    cfg.viewer.enable_shadows = False
    cfg.viewer.env_idx = args.worlds * min(range(len(args.speeds)), key=lambda i: abs(args.speeds[i] - args.video_speed))
    raw = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array" if args.video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    writer = None
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), device=env.device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=env.device)
        actor = runner.get_inference_policy(device=env.device)
        obs, _ = env.reset()
        assert obs["actor"].shape == (raw.num_envs, 61)
        assert raw.action_manager.total_action_dim == 14
        if args.export_onnx:
            export_onnx(runner, raw, actor, obs, args.output)
        robot = raw.scene["robot"]
        feet_sensor = raw.scene.sensors["feet_ground_contact"]
        physics_feet = []
        compute_substep_metrics = raw.metrics_manager.compute_substep

        def sample_foot_contacts():
            compute_substep_metrics()
            physics_feet.append(feet_sensor.data.found.reshape(raw.num_envs, 2, -1).any(-1))

        raw.metrics_manager.compute_substep = sample_foot_contacts
        if args.video:
            writer = imageio.get_writer(args.output / "run.mp4", fps=25, quality=8)
            raw._offline_renderer._opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
            w, x, y, z = robot.data.root_link_quat_w[cfg.viewer.env_idx].tolist()
            yaw = math.degrees(math.atan2(2. * (w * z + x * y), 1. - 2. * (y * y + z * z)))
            raw._offline_renderer._cam.azimuth = cfg.viewer.azimuth + yaw
        target = torch.tensor(args.speeds, device=env.device).repeat_interleave(args.worlds)
        samples = []
        dt = raw.step_dt
        for tick in range(round(END / dt)):
            t = tick * dt
            factor = max(0., min(1., (t - SETTLE) / RAMP, (RUN_END + RAMP - t) / RAMP))
            commands = raw.command_manager.get_command("twist")
            commands.zero_()
            commands[:, 0] = target * factor
            obs["actor"][:, 48:] = 0.
            obs["actor"][:, 48] = commands[:, 0]
            action = actor(obs)
            assert action.shape == (raw.num_envs, 14) and torch.isfinite(action).all()
            obs, _, done, _ = env.step(action)
            assert not done.any() and (raw.episode_length_buf == tick + 1).all()
            data = robot.data
            gravity = data.projected_gravity_b
            vel = data.root_link_lin_vel_b
            tilt = torch.rad2deg(torch.acos((-gravity[:, 2]).clamp(-1., 1.)))
            lean = torch.rad2deg(torch.atan2(gravity[:, 0], -gravity[:, 2]))
            feet = feet_sensor.data.found.reshape(raw.num_envs, 2, -1).any(-1)
            contact = [(raw.scene.sensors[name].data.found > 0).reshape(raw.num_envs, -1).any(1) for name in SENSORS]
            force = feet_sensor.data.force.norm(dim=-1).amax(dim=1)
            samples.append(torch.column_stack((vel[:, 0], data.root_link_pos_w[:, 2], tilt, lean,
                                               vel[:, 1], feet, *contact, force)).cpu().numpy())
            if writer is not None and tick % 2 == 0:
                writer.append_data(raw.render())
        trace = np.stack(samples)
        assert np.isfinite(trace).all()
        substep_feet = torch.stack(physics_feet).cpu().numpy()
        assert len(substep_feet) == cfg.decimation * len(trace)
        np.savez_compressed(args.output / "trace.npz", trace=trace, substep_feet=substep_feet,
                            control_dt=dt, physics_dt=raw.physics_dt)
        report = summarize(trace, args.speeds, args.worlds, dt, substep_feet, raw.physics_dt)
        return report
    finally:
        if writer is not None:
            writer.close()
        env.close()


def export_onnx(runner, raw, actor, obs, folder):
    import onnxruntime as ort

    path = folder / "policy.onnx"
    runner.export_policy_to_onnx(str(folder), path.name)
    metadata = exporter_utils.get_base_metadata(raw, "tyranno_run")
    assert len(metadata["joint_names"]) == 14
    exporter_utils.attach_metadata_to_onnx(str(path), metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    sample = obs[:1].cpu()
    actual, = session.run(None, {session.get_inputs()[0].name: sample["actor"].numpy()})
    expected = deepcopy(actor).cpu()(sample).numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=BASELINE / "walk.pt")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--worlds", type=int, default=12, help="Worlds per command")
    p.add_argument("--speeds", type=float, nargs="+", default=[0., .2, .3, .4, .5, .58])
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--video", action="store_true")
    p.add_argument("--video-speed", type=float, default=.4)
    p.add_argument("--export-onnx", action="store_true")
    args = p.parse_args()
    if args.worlds < 1 or any(not np.isfinite(s) or s < 0. for s in args.speeds):
        p.error("Use positive world count and finite nonnegative speed commands")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    report = evaluate(args)
    (args.output / "results.json").write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint.resolve()), seed=args.seed, results=report), indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
