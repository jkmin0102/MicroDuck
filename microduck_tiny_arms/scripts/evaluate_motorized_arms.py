"""Simulate FS0307 shoulders driven by the XIAO RP2040 command waveform."""

import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch
from mjlab.actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.torch import configure_torch_backends

from play_walk_recovery import ROOT, TASK, load_actor, make_cfg
from recovery_snapshot import physics_health, sha256

from spiral_tail import DRIVES, add_spiral_tail, drive_names, hinge_names, load_design, servo_joints, shaft_targets
from tyranno_appearance import CREAM, GREEN, LIGHT_GREEN, apply_face

FIRMWARE = ROOT / "hardware/tiny_arms_v1"
sys.path.insert(0, str(FIRMWARE))
from waveform import LEAD_IN_MS, MICROSECONDS_PER_DEGREE, PERIOD_MS, PWM_HZ, WAVE_MS, wave_offset_us

SHOULDERS = ("tiny_arm_left_shoulder", "tiny_arm_right_shoulder")
SERVO_SIZE_MM = (20., 8.3, 17.3)
SERVO_GRAMS = 4.4
BOARD_SIZE_MM = (3.5, 21., 17.8)  # Thickness is a packaging assumption.
SHOULDER_SERVOS = ("tiny_arm_left_motor_mount", "tiny_arm_right_motor_mount")
ARM_SHAFT_M = (.016, .029, .026)  # Existing shoulder axis in trunk coordinates.
ARM_ORANGE = (.97, .40, .065, 1.)
CLAW_IVORY = (.96, .87, .64, 1.)
HORN_BLUE = (.21, .63, .85, 1.)
# Coordinates relative to the shaft, in metres. The elbow and fingers are
# fixed to the horn, so the shoulder is the only degree of freedom per arm.
ELBOW = (.008, .008, -.021)
WRIST = (.030, .008, -.013)
ARM_SEGMENTS = (
    ("upper", (0., .005, 0.), ELBOW, .0048, .40, ARM_ORANGE),
    ("fore", ELBOW, WRIST, .0038, .33, ARM_ORANGE),
    ("palm", (.029, .008, -.013), (.037, .008, -.011), .0035, .10, ARM_ORANGE),
    ("inner_digit", (.036, .0050, -.011), (.044, .0035, -.011), .0022, .035, ARM_ORANGE),
    ("outer_digit", (.036, .0110, -.011), (.043, .0125, -.011), .0022, .035, ARM_ORANGE),
    ("inner_claw", (.043, .0035, -.011), (.047, .0030, -.016), .0015, .035, CLAW_IVORY),
    ("outer_claw", (.042, .0125, -.011), (.046, .0130, -.015), .0015, .035, CLAW_IVORY),
    ("horn", (0., .0045, 0.), (.005, .0055, -.011), .0030, .02, HORN_BLUE),
)
SERVO = dict(stiffness=.12, damping=.002, armature=.000002,
             effort_limit=.5 * 9.80665 * .01, saturation_effort=.5 * 9.80665 * .01,
             velocity_limit=math.radians(60) / .1)

SETTLE_S = 3.
WAVE_START_S = SETTLE_S + LEAD_IN_MS / 1000
WAVE_END_S = WAVE_START_S + WAVE_MS / 1000
WALK_START_S = .5 * (WAVE_START_S + WAVE_END_S)
END_S = WAVE_END_S + 3.


def motorized_spec(base_spec, arm_grams, mount_grams, board_grams, style="classic", spiral_design=None):
    spec = base_spec()
    trunk = spec.body("trunk_base")
    servo_half_width = SERVO_SIZE_MM[1] / 2000
    arm_mass = arm_grams * .001
    for side, sign, shoulder, servo_name in zip(("left", "right"), (1, -1), SHOULDERS, SHOULDER_SERVOS):
        # Preserve the original FS0307 case and shoulder positions. The arm
        # now hangs explicitly from the output hinge on the fixed case.
        x, y, z = ARM_SHAFT_M
        housing = trunk.add_body(name=servo_name, pos=(x - .005, sign * (y - servo_half_width), z))
        housing.add_geom(name=f"tiny_arm_{side}_motor_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=tuple(v / 2000 for v in SERVO_SIZE_MM), mass=.001 * SERVO_GRAMS,
                         contype=1, conaffinity=1, rgba=(.13, .16, .19, 1.))
        if mount_grams > SERVO_GRAMS:
            mount = housing.add_body(name=f"tiny_arm_{side}_fasteners")
            mount.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(.004, 0., 0.),
                           mass=.001 * (mount_grams - SERVO_GRAMS), contype=0, conaffinity=0,
                           rgba=(0., 0., 0., 0.))
        arm = housing.add_body(name=f"tiny_arm_{side}", pos=(.005, sign * servo_half_width, 0.))
        arm.add_joint(name=shoulder, type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0., -1., 0.),
                      limited=True, range=(-math.radians(25), math.radians(25)))
        arm.add_geom(name=f"tiny_arm_{side}_output_hub", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                     fromto=(0., 0., 0., 0., sign * .0055, 0.),
                     size=(.0048, 0., 0.), mass=arm_mass * .01, contype=1, conaffinity=1,
                     rgba=HORN_BLUE)
        for part, start, end, radius, fraction, color in ARM_SEGMENTS:
            x0, y0, z0 = start
            x1, y1, z1 = end
            if style == "tyranno" and part != "horn":
                # Stubbier limbs and rounded fingertips on the baby-dino style.
                x0, x1 = x0 * .78, x1 * .78
                z0, z1 = z0 * .76, z1 * .76
                if part == "upper":
                    radius *= 1.16
                elif part in ("fore", "palm"):
                    radius *= 1.12
                if part.endswith("claw"):
                    radius *= 1.65
                    color = CREAM
                else:
                    color = GREEN if part == "upper" else LIGHT_GREEN
            arm.add_geom(name=f"tiny_arm_{side}_{part}_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                         fromto=(x0, sign * y0, z0, x1, sign * y1, z1), size=(radius, 0., 0.),
                         mass=arm_mass * fraction, contype=1, conaffinity=1, condim=1, rgba=color)
    board = trunk.add_body(name="xiao_rp2040", pos=(-.049, 0., .025))
    board.add_geom(name="xiao_rp2040_housing", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=tuple(v / 2000 for v in BOARD_SIZE_MM), mass=.001 * board_grams,
                   contype=1, conaffinity=1, rgba=(.08, .19, .13, 1.))
    if style == "tyranno":
        apply_face(spec, decorative_tail=spiral_design is None)
    if spiral_design is not None:
        add_spiral_tail(spec, spiral_design)
    return spec


def motorized_cfg(args, design):
    cfg = make_cfg(args.num_envs, args.seed)
    policy_joints = install_motorized_appendages(cfg, args, design)
    cfg.rewards = {}  # An inference trial; no training terms use the new joints.
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = .48, -9., args.camera_azimuth
    cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs = 960, 720, 0
    return cfg, policy_joints


def install_motorized_appendages(cfg, args, design):
    robot = cfg.scene.entities["robot"]
    nominal = robot.spec_fn()
    policy_joints = tuple(act.target for act in nominal.actuators)
    assert len(policy_joints) == 14
    robot.spec_fn = partial(motorized_spec, robot.spec_fn, args.arm_grams, args.mount_grams,
                            args.board_grams, args.style, design)
    # Keep the learned offsets and sensor delays on the same 14 servo joints.
    bam, = robot.articulation.actuators
    bam.target_names_expr = policy_joints
    robot.articulation.actuators = (bam, DcMotorActuatorCfg(target_names_expr=SHOULDERS, **SERVO))
    robot.init_state.joint_pos.update({name: 0. for name in SHOULDERS})
    if design is not None:
        robot.articulation.actuators += (DcMotorActuatorCfg(target_names_expr=servo_joints(design), **SERVO),)
        robot.init_state.joint_pos.update({name: 0. for name in servo_joints(design) + hinge_names(design)})
        tail = ContactMatch(mode="geom", pattern=r"spiral_tail_.*_collision", entity="robot")
        cfg.scene.sensors += (ContactSensorCfg(name="tail_floor", primary=tail,
                                              secondary=ContactMatch(mode="body", pattern="terrain"),
                                              fields=("found",), reduce="netforce", num_slots=1),)
    cfg.actions["joint_pos"].actuator_names = policy_joints
    for group in ("actor", "critic"):
        for name in ("joint_pos", "joint_vel"):
            term = cfg.observations[group].terms[name]
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=policy_joints, preserve_order=True)
    for event in cfg.events.values():
        if event is not None and event.func.__name__ == "reset_joints_by_offset":
            event.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=policy_joints, preserve_order=True)
    arm_geoms = ContactMatch(mode="geom", pattern=r"tiny_arm_(left|right)_(.*_collision|output_hub|motor_housing)", entity="robot")
    for name, secondary in (("arm_floor", ContactMatch(mode="body", pattern="terrain")),
                            ("arm_self", ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"))):
        cfg.scene.sensors += (ContactSensorCfg(name=name, primary=arm_geoms, secondary=secondary,
                                              fields=("found",), reduce="netforce", num_slots=1),)
    return policy_joints


def shoulder_target(t, amplitude, period):
    elapsed_ms = round(t * 1000) - round(WAVE_START_S * 1000)
    # Firmware rounds its mirrored pulses to integer microseconds. Joint axes
    # here are aligned, so those pulses resolve to the same angle on both sides.
    pulse_offset = round(wave_offset_us(elapsed_ms, amplitude * MICROSECONDS_PER_DEGREE, period * 1000))
    return math.radians(pulse_offset / MICROSECONDS_PER_DEGREE)


def verify_shoulder_transmissions(model):
    """Check that each MuJoCo actuator drives the shaft on the case's child body."""
    links = []
    for side, joint_name, case in zip(("left", "right"), SHOULDERS, SHOULDER_SERVOS):
        shaft = model.joint(f"robot/{joint_name}").id
        arm = model.body(f"robot/tiny_arm_{side}").id
        housing = model.body(f"robot/{case}").id
        candidates = np.flatnonzero((model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                                    & (model.actuator_trnid[:, 0] == shaft))
        assert len(candidates) == 1 and model.jnt_type[shaft] == mujoco.mjtJoint.mjJNT_HINGE
        assert model.jnt_bodyid[shaft] == arm and model.body_parentid[arm] == housing
        assert model.body_parentid[housing] == model.body("robot/trunk_base").id
        links.append(dict(housing=case, hinge=joint_name, arm=f"tiny_arm_{side}",
                          actuator=model.actuator(int(candidates[0])).name))
    return links


def verify_tail_transmissions(model, design):
    links = []
    for axis, pair, *_ in DRIVES[:design["axes"]]:
        joint, housing, drum = drive_names(axis)
        spool = model.body(f"robot/{drum}").id
        case = model.body(f"robot/{housing}").id
        shaft = model.joint(f"robot/{joint}").id
        candidates = np.flatnonzero((model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                                    & (model.actuator_trnid[:, 0] == shaft))
        assert len(candidates) == 1 and model.jnt_type[shaft] == mujoco.mjtJoint.mjJNT_HINGE
        assert model.jnt_bodyid[shaft] == spool and model.body_parentid[spool] == case
        assert model.body_parentid[case] == model.body("robot/trunk_base").id
        cables = []
        for side in pair:
            name = f"spiral_tail_{side}_cable"
            tendon = model.tendon(f"robot/{name}").id
            anchor = model.site(f"robot/spiral_tail_drum_anchor_{side}").id
            wrap = model.tendon_adr[tendon]
            assert model.wrap_type[wrap] == mujoco.mjtWrap.mjWRAP_SITE
            assert model.wrap_objid[wrap] == anchor and model.site_bodyid[anchor] == spool
            cables.append(name)
        links.append(dict(axis=axis, servo="FEETECH FS0307 approximation", housing=housing,
                          shaft=joint, drum=drum, cables=cables,
                          actuator=model.actuator(int(candidates[0])).name))
    return links


def mass_properties(spec, joint_pose):
    model = spec.compile()
    data = mujoco.MjData(model)
    for pattern, angle in joint_pose.items():
        for joint in spec.joints:
            if re.fullmatch(pattern, joint.name):
                data.qpos[model.joint(joint.name).qposadr[0]] = angle
    mujoco.mj_forward(model, data)
    trunk = model.body("trunk_base").id
    rotation = data.xmat[trunk].reshape(3, 3)
    com = data.subtree_com[trunk]
    delta = (data.xipos - com) @ rotation
    inertia = np.zeros((3, 3))
    for mass, principal, frame, offset in zip(model.body_mass, model.body_inertia, data.ximat, delta):
        axes = rotation.T @ frame.reshape(3, 3)
        inertia += (axes * principal) @ axes.T + mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))
    return dict(mass_kg=float(model.body_mass.sum()),
                com_in_trunk_mm=((com - data.xpos[trunk]) @ rotation * 1000).tolist(),
                inertia_about_com_kg_m2=inertia.tolist())


def compare_mass_properties(args, design):
    robot = make_cfg(1, args.seed).scene.entities["robot"]
    stock = robot.spec_fn()
    head = stock.copy()
    apply_face(head, decorative_tail=False)
    arms = motorized_spec(robot.spec_fn, args.arm_grams, args.mount_grams, args.board_grams)
    complete = motorized_spec(robot.spec_fn, args.arm_grams, args.mount_grams, args.board_grams, args.style, design)
    models = dict(stock=stock, face_only=head, arms_and_board=arms, complete=complete)
    results = {name: mass_properties(spec, robot.init_state.joint_pos) for name, spec in models.items()}
    for result in results.values():
        result["shift_from_stock_mm"] = (np.array(result["com_in_trunk_mm"]) -
                                          results["stock"]["com_in_trunk_mm"]).tolist()
    return dict(axes=["forward", "left", "up"], pose="nominal home pose with appendages centered", models=results)


@torch.inference_mode()
def rollout(args, checkpoint, label, moving, design, baseline_mass):
    cfg, policy_joints = motorized_cfg(args, design)
    video = args.video and moving
    raw = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array" if video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=load_rl_cfg(TASK).clip_actions)
    writer = None
    try:
        robot = raw.scene["robot"]
        arm_ids, names = robot.find_joints(SHOULDERS, preserve_order=True)
        assert tuple(names) == SHOULDERS
        assert tuple(raw.action_manager.get_term("joint_pos").target_names) == policy_joints
        axes = design["axes"] if design is not None else 0
        assert robot.num_actuators == 16 + axes and raw.action_manager.total_action_dim == 14
        model = raw.sim.mj_model
        links = verify_shoulder_transmissions(model)
        tail_transmission = None
        mass = float(model.body_mass.sum())
        added_mass = .002 * (args.arm_grams + args.mount_grams) + .001 * args.board_grams
        if design is not None:
            added_mass += .001 * (design["body_mass_g_assumed"] + axes * design["drive_package_mass_g_assumed"])
            tail_transmission = verify_tail_transmissions(model, design)
            shaft_ids, names = robot.find_joints(servo_joints(design), preserve_order=True)
            assert tuple(names) == servo_joints(design)
            tip_id = robot.find_sites("spiral_tail_tip")[0][0]
            shaft_command = torch.zeros((args.num_envs, axes), device=raw.device)
        assert math.isclose(mass, baseline_mass + added_mass, abs_tol=1e-6)
        assert math.isclose(raw.step_dt, 1 / PWM_HZ) and math.isclose(raw.physics_dt, .005)
        actor = load_actor(env, checkpoint)
        obs, _ = env.reset()
        init_qpos = raw.sim.data.qpos.cpu().numpy().copy()
        init_qvel = raw.sim.data.qvel.cpu().numpy().copy()
        cmd = raw.command_manager.get_command("twist")
        dt = raw.step_dt
        target = torch.zeros((args.num_envs, len(arm_ids)), device=raw.device)
        traces = []
        tail_traces = []
        if video:
            import imageio.v2 as imageio
            writer = imageio.get_writer(args.output / f"{label}.mp4", fps=25, quality=8)
            if design is not None:
                raw._offline_renderer._opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
        for step in range(round(END_S / dt)):
            t = step * dt
            angle = shoulder_target(t, args.angle_deg, args.period) if moving or design is not None else 0.
            target.fill_(angle)
            robot.set_joint_position_target(target, joint_ids=arm_ids)
            if design is not None:
                if moving:
                    for i, command in enumerate(shaft_targets(t, WAVE_START_S, WAVE_END_S)[:axes]):
                        shaft_command[:, i] = command
                robot.set_joint_position_target(shaft_command, joint_ids=shaft_ids)
            cmd[:, 0] = .2 if t >= WALK_START_S else 0.
            obs["actor"][:, 48:] = 0.
            obs["actor"][:, 48:51] = cmd
            assert obs["actor"].shape == (args.num_envs, 61)
            action = actor(obs)
            assert action.shape == (args.num_envs, 14) and torch.isfinite(action).all()
            obs, _, done, _ = env.step(action)
            assert not done.any() and (raw.episode_length_buf == step + 1).all()
            physics_health(raw)
            data = robot.data
            tilt = torch.rad2deg(torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1)))
            floor, self_contact = [(raw.scene.sensors[name].data.found > 0).reshape(args.num_envs, -1).any(1)
                                   for name in ("arm_floor", "arm_self")]
            traces.append(torch.column_stack((data.root_link_pos_w[:, 2], tilt, data.root_link_lin_vel_b[:, 0],
                                              data.root_link_lin_vel_b[:, :2].norm(dim=1),
                                              data.root_link_ang_vel_b[:, 2], data.joint_pos[:, arm_ids],
                                              target[:, 0], floor, self_contact,
                                              data.qfrc_actuator[:, arm_ids])).cpu().numpy())
            if design is not None:
                tail_floor = (raw.scene.sensors["tail_floor"].data.found > 0).reshape(args.num_envs, -1).any(1)
                tip_local = quat_apply_inverse(data.root_link_quat_w,
                                               data.site_pos_w[:, tip_id] - data.root_link_pos_w)
                tail_traces.append(torch.column_stack((tip_local, tail_floor, data.joint_pos[:, shaft_ids],
                                                       shaft_command)).cpu().numpy())
            if writer is not None and step % 2 == 0:
                writer.append_data(raw.render())
        trace = np.stack(traces)
        np.savez_compressed(args.output / f"{label}.npz", trace=trace, qpos=init_qpos, qvel=init_qvel)
        tail_result = None
        if tail_traces:
            tail_trace = np.stack(tail_traces)
            np.save(args.output / f"{label}_tail.npy", tail_trace)
            standing = tail_trace[round(WAVE_START_S / dt):round(WALK_START_S / dt)]
            tail_result = dict(
                floor_contact_trials=int(tail_trace[:, :, 3].any(axis=0).sum()),
                standing_median_tip_travel_m=np.median(np.ptp(standing[:, :, :3], axis=0), axis=0).tolist(),
                standing_median_shaft_travel_deg=np.rad2deg(
                    np.median(np.ptp(standing[:, :, 4:4 + axes], axis=0), axis=0)).tolist(),
            )
        return trace, mass, links, tail_result, tail_transmission
    finally:
        if writer is not None:
            writer.close()
        env.close()


def summarize(trace):
    phases = {}
    dt = .02
    for name, start, end in (("settling", 0., WAVE_START_S), ("standing", WAVE_START_S, WALK_START_S),
                             ("walking", WALK_START_S, WAVE_END_S), ("after_wave", WAVE_END_S, END_S)):
        start_step, end_step = round(start / dt), round(end / dt)
        phase = trace[start_step:end_step].transpose(2, 0, 1)
        height, tilt, vx, speed, yaw, left, right, target, floor, self_contact, torque_left, torque_right = phase
        upright = ((height >= .10) & (tilt <= 20.)).all(axis=0)
        falls = ((height < .075) | (tilt > 50.)).any(axis=0)
        arm_pos = np.stack((left, right))
        phases[name] = dict(
            trials=len(upright), continuously_upright=int(upright.sum()), falls=int(falls.sum()),
            mean_forward_m_s=float(vx.mean()), final_3s_forward_m_s=float(vx[-150:].mean()),
            final_3s_forward_above_05=int((vx[-150:].mean(axis=0) >= .05).sum()) if name == "walking" else None,
            mean_planar_m_s=float(speed.mean()), mean_yaw_rad_s=float(yaw.mean()),
            median_peak_tilt_deg=float(np.median(tilt.max(axis=0))), max_tilt_deg=float(tilt.max()),
            arm_median_travel_deg=float(np.rad2deg(np.median(np.ptp(arm_pos, axis=1)))),
            arm_tracking_rms_deg=float(np.rad2deg(np.sqrt(np.mean((arm_pos - target)**2)))),
            arm_floor_contacts=int(floor.any(axis=0).sum()), arm_self_contacts=int(self_contact.any(axis=0).sum()),
            arm_peak_sampled_torque_nm=float(np.max(np.abs((torque_left, torque_right)))),
        )
    return phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT.parent / "microduck_rl/baselines/walk_recovery_v1/manifest.json")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm-grams", type=float, default=10.)
    parser.add_argument("--mount-grams", type=float, default=5., help="Fixed servo, bracket and wiring mass per side")
    parser.add_argument("--board-grams", type=float, default=2., help="Assumed installed XIAO mass")
    parser.add_argument("--angle-deg", type=float, default=15.)
    parser.add_argument("--period", type=float, default=PERIOD_MS / 1000)
    parser.add_argument("--style", choices=("classic", "tyranno"), default="classic")
    parser.add_argument("--spiral-tail", action="store_true", help="Use the cable-driven OpenSpiRobs tail prototype")
    parser.add_argument("--tail-axes", type=int, choices=(1, 2), default=2, help="Two axes use a four-cable cross section")
    parser.add_argument("--camera-azimuth", type=float, default=148., help="Video camera angle in degrees")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    positive = (args.arm_grams, args.mount_grams, args.board_grams, args.angle_deg, args.period)
    if (any(not math.isfinite(v) or v <= 0. for v in positive) or args.mount_grams < SERVO_GRAMS
            or args.angle_deg > 15. or args.num_envs < 1 or not math.isfinite(args.camera_azimuth)):
        parser.error("Require positive masses/durations and a trial count, mounts >= 4.4g, and commands within ±15 degrees")
    baseline = json.loads(args.baseline.read_text())
    walk_entry = baseline["checkpoints"]["walk"]
    checkpoint = args.baseline.parent / Path(walk_entry["path"]).name
    assert sha256(checkpoint) == walk_entry["sha256"]
    for name, digest in baseline["compatibility_files"].items():
        assert sha256(ROOT / name) == digest, name
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    design = load_design(args.tail_axes) if args.spiral_tail else None
    comparison = compare_mass_properties(args, design)
    baseline_mass = comparison["models"]["stock"]["mass_kg"]
    results = {}
    tail_results = {}
    neutral, active = ("tail_neutral", "tail_curling") if args.spiral_tail else ("servo_parked", "servo_waving")
    for label, moving in ((neutral, False), (active, True)):
        trace, mass, links, tail_result, tail_transmission = rollout(
            args, checkpoint, label, moving, design, baseline_mass)
        results[label] = summarize(trace)
        if tail_result is not None:
            tail_results[label] = tail_result
        print(label, json.dumps(results[label]), flush=True)
    with np.load(args.output / f"{neutral}.npz") as parked, np.load(args.output / f"{active}.npz") as waving:
        assert all(np.array_equal(parked[field], waving[field]) for field in ("qpos", "qvel"))
    assert sha256(checkpoint) == walk_entry["sha256"]
    shaft_axes = [axis for axis, *_ in DRIVES[:args.tail_axes]]
    tail_columns = ["tip_forward_m", "tip_left_m", "tip_up_m", "floor_contact"]
    tail_columns += [f"shaft_{axis}_rad" for axis in shaft_axes]
    tail_columns += [f"shaft_{axis}_command_rad" for axis in shaft_axes]
    (args.output / "results.json").write_text(json.dumps(dict(
        mass_kg=mass, mass_properties=comparison, arm_grams_each=args.arm_grams, mount_grams_each=args.mount_grams,
        appearance=args.style, face_appearance_collision_enabled=False if args.style == "tyranno" else None,
        servo_model="FEETECH FS0307 nominal 4.8V mechanical specs with estimated PD gains and reflected inertia",
        servo_grams_each=SERVO_GRAMS, servo_size_mm=SERVO_SIZE_MM, servo_parameters=SERVO,
        controller="Seeed Studio XIAO RP2040", board_grams_assumed=args.board_grams, board_size_mm=BOARD_SIZE_MM,
        shoulder_transmissions=links,
        spiral_tail_design=design, tail_results=tail_results,
        tail_transmission=tail_transmission,
        tail_trace_columns=tail_columns if design is not None else None,
        firmware_waveform_sha256=sha256(FIRMWARE / "waveform.py"),
        wave_amplitude_deg=args.angle_deg, wave_period_s=args.period, walk_command_m_s=.2,
        evaluation_windows_s=dict(settling=[0, WAVE_START_S], standing=[WAVE_START_S, WALK_START_S],
                                  walking=[WALK_START_S, WAVE_END_S], after_wave=[WAVE_END_S, END_S]),
        seed=args.seed, paired_initial_qpos_qvel=True, baseline=baseline["id"], walker_sha256=walk_entry["sha256"],
        trace_columns=["height_m", "tilt_deg", "forward_m_s", "planar_m_s", "yaw_rad_s", "left_arm_rad",
                       "right_arm_rad", "target_rad", "arm_floor_contact", "arm_self_contact",
                       "left_servo_torque_nm", "right_servo_torque_nm"],
        source_sha256=sha256(Path(__file__)), appearance_source_sha256=sha256(Path(__file__).with_name("tyranno_appearance.py")),
        training=False, pushes=False, results=results,
    ), indent=2))


if __name__ == "__main__":
    main()
