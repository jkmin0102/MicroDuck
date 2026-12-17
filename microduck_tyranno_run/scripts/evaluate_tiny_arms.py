"""A/B test the frozen team walker with fixed, collidable tiny arms."""

import argparse
from functools import partial
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

from play_walk_recovery import ROOT, TASK, load_actor, make_cfg
from recovery_snapshot import physics_health, sha256
from robustness_cases import task_motion_ok


COMMANDS = {
    "forward": (0.2, 0., 0.), "stand": (0., 0., 0.),
    "turn_left": (0., 0., 0.6), "turn_right": (0., 0., -0.6),
}
# Trunk-local offsets in meters. Each geometry is included in mass/inertia.
MOUNT = (0.016, 0.029, 0.026)
SEGMENTS = (
    ("upper", (0., 0., 0.), (.011, .012, -.015), .006, .50),
    ("fore", (.011, .012, -.015), (.032, .013, -.005), .005, .38),
    ("digit_inner", (.030, .011, -.005), (.040, .010, -.006), .0022, .06),
    ("digit_outer", (.030, .015, -.005), (.039, .019, -.006), .0022, .06),
)


def with_arms(base_spec, grams):
    spec = base_spec()
    trunk = spec.body("trunk_base")
    for side, sign in (("left", 1), ("right", -1)):
        arm = trunk.add_body(name=f"tiny_arm_{side}", pos=(MOUNT[0], sign * MOUNT[1], MOUNT[2]))
        for name, start, end, radius, fraction in SEGMENTS:
            x0, y0, z0 = start
            x1, y1, z1 = end
            arm.add_geom(name=f"tiny_arm_{side}_{name}_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                         size=(radius, 0., 0.), fromto=(x0, sign * y0, z0, x1, sign * y1, z1),
                         mass=grams * .001 * fraction, contype=1, conaffinity=1, condim=1,
                         rgba=(.89, .39, .10, 1.))
    return spec


@torch.inference_mode()
def evaluate(grams, args, checkpoint, output):
    cfg = make_cfg(args.num_envs, args.seed)
    robot_cfg = cfg.scene.entities["robot"]
    nominal = robot_cfg.spec_fn().compile()
    if grams:
        robot_cfg.spec_fn = partial(with_arms, robot_cfg.spec_fn, grams)
        cfg.scene.sensors += (ContactSensorCfg(
            name="tiny_arm_ground", primary=ContactMatch(mode="geom", pattern=r"tiny_arm_.*_collision", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found",),
            reduce="netforce", num_slots=1,
        ),)
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = .55, -12., 55.
    cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs = 640, 480, 0
    raw = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if args.video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=load_rl_cfg(TASK).clip_actions)
    try:
        dt = raw.step_dt
        assert math.isclose(dt, .02) and math.isclose(raw.cfg.sim.mujoco.timestep, .005)
        model = raw.sim.mj_model
        mass = float(model.body_mass.sum())
        assert math.isclose(mass - float(nominal.body_mass.sum()), 2 * grams * .001, abs_tol=1e-6)
        assert (model.nq, model.nv) == (nominal.nq, nominal.nv)
        assert raw.action_manager.total_action_dim == 14
        actor = load_actor(env, checkpoint)
        obs, _ = env.reset()
        assert obs["actor"].shape == (args.num_envs, 61)
        initial_qpos = raw.sim.data.qpos.cpu().numpy().copy()
        initial_qvel = raw.sim.data.qvel.cpu().numpy().copy()
        names = list(COMMANDS)
        groups = np.arange(args.num_envs) % len(names)
        targets = torch.tensor(list(COMMANDS.values()), dtype=torch.float32, device=raw.device)[groups]
        robot = raw.scene["robot"].data
        cmd = raw.command_manager.get_command("twist")
        writer = None
        if args.video:
            import imageio.v2 as imageio
            writer = imageio.get_writer(output / f"arm_{grams:g}g.mp4", fps=25, quality=8)
        samples = []
        floor_contact = torch.zeros(args.num_envs, dtype=torch.bool, device=raw.device)
        try:
            for step in range(round(args.seconds / dt)):
                walking_test = step >= round(3 / dt)
                cmd[:] = targets if walking_test else 0.
                obs["actor"][:, 48:] = 0.
                obs["actor"][:, 48:51] = cmd
                action = actor(obs)
                assert action.shape == (args.num_envs, 14) and torch.isfinite(action).all()
                obs, _, done, _ = env.step(action)
                assert not done.any() and (raw.episode_length_buf == step + 1).all()
                physics_health(raw)
                tilt = torch.rad2deg(torch.acos((-robot.projected_gravity_b[:, 2]).clamp(-1, 1)))
                velocity = robot.root_link_lin_vel_b
                omega = robot.root_link_ang_vel_b
                samples.append(torch.stack((robot.root_link_pos_w[:, 2], tilt, velocity[:, 0], omega[:, 2],
                                            velocity[:, :2].norm(dim=-1), omega.norm(dim=-1)), dim=1).cpu().numpy())
                if grams:
                    found = raw.scene.sensors["tiny_arm_ground"].data.found
                    floor_contact |= (found > 0).reshape(args.num_envs, -1).any(dim=1)
                if writer is not None and step % 2 == 0:
                    writer.append_data(raw.render())
        finally:
            if writer is not None:
                writer.close()
        data = np.stack(samples)
        np.savez_compressed(output / f"arm_{grams:g}g.npz", samples=data, commands=targets.cpu().numpy(),
                            initial_qpos=initial_qpos, initial_qvel=initial_qvel)
        stable = (data[..., 0] >= .10) & (data[..., 1] <= 20.)
        fell = ((data[..., 0] < .075) | (data[..., 1] > 50.)).any(axis=0)
        settled = stable[round(2 / dt):round(3 / dt)].all(axis=0)
        final = data[-round(3 / dt):]
        mean = final[..., 2:].mean(axis=0)
        passed = stable[-round(3 / dt):].all(axis=0) & ~fell
        passed &= [task_motion_ok(COMMANDS[names[group]], *s) for group, s in zip(groups, mean)]
        return dict(grams_per_arm=grams, compiled_mass_kg=mass, settled=int(settled.sum()),
                    fell=int(fell.sum()), arm_floor_contact_trials=int(floor_contact.sum()),
                    results={name: dict(trials=int(mask.sum()), passed=int(passed[mask].sum()),
                                        mean_vx=float(mean[mask, 0].mean()), mean_wz=float(mean[mask, 1].mean()),
                                        median_peak_tilt_deg=float(np.median(final[:, mask, 1].max(axis=0))))
                             for index, name in enumerate(names) if (mask := groups == index).any()})
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT.parent / "microduck_rl/baselines/walk_recovery_v1/manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm-grams", type=float, nargs="+", default=[10., 20.])
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    if (args.num_envs < len(COMMANDS) or not math.isfinite(args.seconds) or args.seconds < 6
            or any(not math.isfinite(v) or v <= 0 for v in args.arm_grams)
            or len(set(args.arm_grams)) != len(args.arm_grams)):
        parser.error("Use at least four environments, six seconds and distinct positive arm masses")
    baseline = args.baseline.resolve()
    manifest = json.loads(baseline.read_text())
    entry = manifest["checkpoints"]["walk"]
    checkpoint = baseline.parent / Path(entry["path"]).name
    assert sha256(checkpoint) == entry["sha256"]
    for name, digest in manifest["compatibility_files"].items():
        assert sha256(ROOT / name) == digest, name
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    results = []
    for grams in (0., *args.arm_grams):
        result = evaluate(grams, args, checkpoint, args.output)
        print(json.dumps(result), flush=True)
        results.append(result)
    with np.load(args.output / "arm_0g.npz") as control:
        paired_init = {}
        for grams in args.arm_grams:
            with np.load(args.output / f"arm_{grams:g}g.npz") as modified:
                paired_init[f"{grams:g}"] = all(np.array_equal(control[key], modified[key])
                                                for key in ("initial_qpos", "initial_qvel"))
    assert sha256(checkpoint) == entry["sha256"]
    (args.output / "results.json").write_text(json.dumps(dict(
        baseline=manifest["id"], checkpoint_sha256=entry["sha256"], seed=args.seed,
        seconds=args.seconds, trials_per_model=args.num_envs, initial_stand_seconds=3,
        commands=COMMANDS, arms_mount_m=MOUNT, arms_segments_m=SEGMENTS,
        sample_columns=["height_m", "tilt_deg", "forward_m_s", "yaw_rad_s", "planar_m_s", "angular_rad_s"],
        training=False, pushes=False, paired_initial_qpos_qvel=paired_init, results=results,
    ), indent=2))


if __name__ == "__main__":
    main()
