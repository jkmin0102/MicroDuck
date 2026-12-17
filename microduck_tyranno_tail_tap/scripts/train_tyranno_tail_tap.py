"""Optimize a separate two-servo tail gesture against real simulated ball contact."""

import argparse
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
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

from mjlab_microduck.robot.spiral_tail import load_design, servo_joints
from mjlab_microduck.robot.tyranno import SHOULDERS
from mjlab_microduck.tasks.microduck_tyranno_run_env_cfg import TASK
from mjlab_microduck.tasks.microduck_tyranno_tail_tap_env_cfg import BALL_OFFSET, BALL_RADIUS, make_tyranno_tail_tap_cfg

ROOT = Path(__file__).resolve().parents[1]
STAND = ROOT.parent / "microduck_tyranno_run/logs/tyranno_run/overnight_20261119/best.pt"
DURATION = 3.2
READY = .82
CUE_TIME = .40
RECENTER_TIME = .52
# Pitch at the strike, yaw wind-up, yaw follow-through, swing seconds.
LOW = np.array([-.80, -.78, -.81, .12])
HIGH = np.array([.80, .78, .81, .54])
START = np.array([-.50, -.45, .68, .27])
# The last five entries control follow-through, snapback, tail lift, shoulder
# amplitude and trunk yaw rate. They are absent from the gentle tap policy.
DYNAMIC_LOW = np.array([-.81, .46, -.82, .065, .065, .34, .44, .29, .07])
DYNAMIC_HIGH = np.array([-.50, .82, -.68, .18, .25, .68, .74, .41, .24])
DYNAMIC_START = np.array([-.79, .79, -.82, .10, .16, .47, .53, .35, .15])
DYNAMIC_SPREAD = np.array([.08, .14, .045, .045, .06, .11, .14, .07, .075])


def ease(value):
    return .5 - .5 * torch.cos(math.pi * value.clamp(0., 1.))


def targets(time_s, params):
    """A wind-up, a quick sweep, and a slower release back to neutral."""
    pitch, wind, strike, duration = params.unbind(-1)
    pre = ease(torch.full_like(pitch, (time_s - READY) / CUE_TIME))
    swing_time = time_s - READY - CUE_TIME
    hit = ease(swing_time / duration)
    recovery = ease((swing_time - duration - .10) / RECENTER_TIME)
    return torch.stack((pitch * pre * (1. - recovery),
                        (wind * pre * (1. - hit) + strike * hit) * (1. - recovery)), dim=-1)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_env(count, seed, offset, noise, checkpoint, video=False):
    cfg = make_tyranno_tail_tap_cfg(count, seed, offset, noise)
    agent = load_rl_cfg(TASK)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array" if video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), device=env.device)
        runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=env.device)
        actor = runner.get_inference_policy(device=env.device)
        assert env.get_observations()["actor"].shape == (count, 61)
        assert raw.action_manager.total_action_dim == 14
        return env, actor
    except BaseException:
        env.close()
        raise


SERVO_DEADBAND_RAD = math.radians(.5)  # ~5 us analog PWM deadband on FS0307.


class TapMotion:
    """Hardware-realizable open-loop tail/arm PWM controller with latency and deadband.

    By default (`oracle_contact=False`), recoil is purely time-scheduled on the
    XIAO RP2040 (no impossible 0.012 N MuJoCo tail-tip contact sensor and no
    unwired body-yaw injection into the standing RL actor). Both tail and arm
    FS0307 targets include 1-step (20 ms @ 50 Hz) PWM latency and ±0.5° deadband.
    """

    def __init__(self, raw, params, *, oracle_contact: bool = False):
        if params.ndim != 2 or params.shape[1] not in (4, 9):
            raise ValueError("Expected four gentle-tap or nine recoil parameters per environment")
        self.robot = raw.scene["robot"]
        self.joint_ids = self.robot.find_joints(servo_joints(load_design()), preserve_order=True)[0]
        self.arm_ids = self.robot.find_joints(SHOULDERS, preserve_order=True)[0]
        self.params = params
        self.oracle_contact = oracle_contact
        self.contact_time = torch.full_like(params[:, 0], float("inf"))
        n = params.shape[0]
        self._pending_tail = torch.zeros((n, 2), dtype=params.dtype, device=params.device)
        self._applied_tail = torch.zeros((n, 2), dtype=params.dtype, device=params.device)
        self._pending_arms = torch.zeros((n, 2), dtype=params.dtype, device=params.device)
        self._applied_arms = torch.zeros((n, 2), dtype=params.dtype, device=params.device)

    @property
    def dynamic(self):
        return self.params.shape[1] > 4

    def observe_contact(self, time_s, force):
        if not self.oracle_contact:
            return
        if self.dynamic and time_s > READY + CUE_TIME + .02:
            during_strike = time_s <= READY + CUE_TIME + self.params[:, 3] + .21
            self.contact_time = torch.where((force >= .012) & during_strike & self.contact_time.isinf(),
                                            torch.full_like(force, time_s), self.contact_time)

    @staticmethod
    def _apply_deadband(current, desired):
        return torch.where((desired - current).abs() >= SERVO_DEADBAND_RAD, desired, current)

    def command(self, actor, obs, time_s):
        p = self.params
        obs["actor"][:, 48:] = 0.
        arms_cmd = None
        if not self.dynamic:
            tail_cmd = targets(time_s, p)
        else:
            pitch, wind, strike, duration, hold, snapback, lift, arms, counter = p.unbind(-1)
            time = time_s - READY - CUE_TIME
            windup = ease(torch.full_like(wind, (time_s - READY) / CUE_TIME))
            sweep = ease(time / duration)
            dip = ease(torch.full_like(wind, (time + .18) / .23))
            if self.oracle_contact:
                release = torch.minimum(self.contact_time - READY - CUE_TIME + hold, duration + .21)
                reacted = self.contact_time.isfinite().to(p.dtype)
            else:
                # Open-loop timed recoil on XIAO RP2040 (no tactile tip sensor).
                release = duration + hold
                reacted = torch.ones_like(duration)
            snap = ease((time - release) / .17)
            settle = ease((time - release - .17) / .50)
            dorsal = pitch * (.35 * windup + .65 * dip)
            tail_cmd = torch.stack(((dorsal * (1. - snap) + lift * snap * reacted) * (1. - settle),
                                    ((wind * windup * (1. - sweep) + strike * sweep) * (1. - snap)
                                     + snapback * snap * reacted) * (1. - settle)), dim=-1)
            brace = arms * (.30 * windup + .70 * sweep - (1. + .60 * reacted) * snap) * (1. - settle)
            arms_cmd = torch.stack((brace, -.72 * brace), dim=-1)
            if self.oracle_contact:
                obs["actor"][:, 50] = counter * (sweep - (1. + .55 * reacted) * snap) * (1. - settle)
        # 1-step (20 ms @ 50 Hz) PWM latency + ±0.5° analog servo deadband.
        self._applied_tail = self._apply_deadband(self._applied_tail, self._pending_tail)
        self._pending_tail = tail_cmd
        self.robot.set_joint_position_target(self._applied_tail, joint_ids=self.joint_ids)
        if arms_cmd is not None:
            self._applied_arms = self._apply_deadband(self._applied_arms, self._pending_arms)
            self._pending_arms = arms_cmd
            self.robot.set_joint_position_target(self._applied_arms, joint_ids=self.arm_ids)
        return actor(obs)


def heading(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2. * (w * z + x * y), 1. - 2. * (y.square() + z.square()))


def contact_force_substeps(sensor):
    history = sensor.data.force_history
    return history.norm(dim=-1).amax(dim=1)


@torch.inference_mode()
def rollout(env, actor, parameters, writer=None):
    obs, _ = env.reset()
    raw = env.unwrapped
    count, dt = env.num_envs, raw.step_dt
    params = torch.as_tensor(parameters, dtype=torch.float32, device=env.device)
    robot, ball = raw.scene["robot"], raw.scene["ball"]
    motion = TapMotion(raw, params)
    tip = robot.find_sites("spiral_tail_tip")[0][0]
    initial = ball.data.root_link_pos_w.clone()
    start_robot = robot.data.root_link_pos_w.clone()
    if writer is not None:
        index = raw.cfg.viewer.env_idx
        camera = raw._offline_renderer._cam
        camera.lookat[:] = np.array(raw.cfg.viewer.lookat) + raw.scene.env_origins[index].cpu().numpy()
    goal_dir = initial[:, :2] - start_robot[:, :2]
    goal_y = torch.sign(goal_dir[:, 1])
    pre_displacement = torch.zeros(count, device=env.device)
    hit_peak = torch.zeros_like(pre_displacement)
    contact_time = torch.zeros_like(pre_displacement)
    contact_bursts = torch.zeros(count, dtype=torch.int64, device=env.device)
    speed_peak = torch.zeros_like(pre_displacement)
    body_drift = torch.zeros_like(pre_displacement)
    initial_gap = torch.full_like(pre_displacement, float("inf"))
    min_gap = initial_gap.clone()
    max_tilt = torch.zeros_like(pre_displacement)
    hit, other_hit = (torch.zeros(count, dtype=torch.bool, device=env.device) for _ in range(2))
    first_touch_time = torch.full_like(speed_peak, -1.)
    was_touching = hit.clone()
    floor = hit.clone()
    end_stable = torch.ones_like(hit)
    tip_min = torch.full((count, 3), float("inf"), device=env.device)
    tip_max = -tip_min.clone()
    previous_tip = robot.data.site_pos_w[:, tip].clone()
    tip_speed_peak = torch.zeros_like(speed_peak)
    start_yaw = heading(robot.data.root_link_quat_w)
    yaw_min, yaw_max = torch.zeros_like(speed_peak), torch.zeros_like(speed_peak)
    arm_start = robot.data.joint_pos[:, motion.arm_ids].clone()
    arm_min, arm_max = arm_start.clone(), arm_start.clone()
    hit_tip_peak = torch.full_like(speed_peak, -float("inf"))
    rebound = torch.zeros_like(speed_peak)
    hit_tip_low = torch.full_like(speed_peak, float("inf"))
    rebound_up = torch.zeros_like(speed_peak)
    for step in range(round(DURATION / dt)):
        t = step * dt
        obs, _, done, _ = env.step(motion.command(actor, obs, t))
        assert not done.any() and (raw.episode_length_buf == step + 1).all()
        xyz = ball.data.root_link_pos_w
        velocity = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
        disp = (xyz[:, :2] - initial[:, :2]).norm(dim=-1)
        tip_pos = robot.data.site_pos_w[:, tip]
        gap = (xyz - tip_pos).norm(dim=-1) - BALL_RADIUS
        tail_samples = contact_force_substeps(raw.scene.sensors["tail_ball"])
        tail_force = tail_samples.amax(dim=-1)
        motion.observe_contact(t, tail_force)
        other_force = contact_force_substeps(raw.scene.sensors["ball_other_robot"]).amax(dim=-1)
        touching = tail_force > .005
        contact_time += (tail_samples > .005).sum(1) * raw.physics_dt
        contact_bursts += touching & ~was_touching
        was_touching = touching
        registered = (tail_force > .005) & (t >= READY) & ~other_hit
        first_touch_time = torch.where(registered & ~hit, torch.full_like(speed_peak, t), first_touch_time)
        hit |= registered
        outward_tip = (tip_pos[:, 1] - start_robot[:, 1]) * goal_y
        hit_tip_peak = torch.where(hit, torch.maximum(hit_tip_peak, outward_tip), hit_tip_peak)
        rebound = torch.maximum(rebound, hit_tip_peak - outward_tip)
        tip_height = tip_pos[:, 2] - robot.data.root_link_pos_w[:, 2]
        hit_tip_low = torch.where(hit, torch.minimum(hit_tip_low, tip_height), hit_tip_low)
        rebound_up = torch.maximum(rebound_up, tip_height - hit_tip_low)
        other_hit |= other_force > .005
        hit_peak = torch.maximum(hit_peak, tail_force)
        speed_peak = torch.maximum(speed_peak, velocity)
        tilt = torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1., 1.)))
        max_tilt = torch.maximum(max_tilt, tilt)
        for name in ("tail_floor", "arm_floor", "tyranno_head_floor"):
            floor |= raw.scene.sensors[name].data.found.reshape(count, -1).any(1)
        if t < READY:
            pre_displacement = torch.maximum(pre_displacement, disp)
            initial_gap = torch.minimum(initial_gap, gap)
        else:
            yaw = heading(robot.data.root_link_quat_w) - start_yaw
            yaw_min, yaw_max = torch.minimum(yaw_min, yaw), torch.maximum(yaw_max, yaw)
            shoulders = robot.data.joint_pos[:, motion.arm_ids]
            arm_min, arm_max = torch.minimum(arm_min, shoulders), torch.maximum(arm_max, shoulders)
            tip_speed_peak = torch.maximum(tip_speed_peak, (tip_pos - previous_tip).norm(dim=-1) / dt)
            min_gap = torch.minimum(min_gap, gap)
            tip_min = torch.minimum(tip_min, tip_pos - start_robot)
            tip_max = torch.maximum(tip_max, tip_pos - start_robot)
        previous_tip.copy_(tip_pos)
        if t > DURATION - .45:
            speed = robot.data.root_link_lin_vel_b.norm(dim=1)
            end_stable &= (tilt < 12.) & (speed < .10) & (robot.data.root_link_pos_w[:, 2] > .09)
        body_drift = torch.maximum(body_drift, (robot.data.root_link_pos_w - start_robot)[:, :2].norm(dim=-1))
        if writer is not None and step % 2 == 0:
            writer.append_data(raw.render())
    delta = ball.data.root_link_pos_w[:, :2] - initial[:, :2]
    distance = delta.norm(dim=-1)
    lateral = delta[:, 1] * goal_y
    safe = end_stable & ~floor & ~other_hit & (max_tilt < 22) & (pre_displacement < .006)
    success = safe & hit & (distance >= .035) & (distance <= .32) & (lateral >= .020) & (speed_peak <= .68)
    # A contact must transfer lateral motion. Cap distance credit so a gentle tap
    # is preferred to launching the ball. Clearance only helps discover the contact.
    score = -min_gap.clamp(0., .12) * 14 - body_drift * 3
    score += safe.float() * .6 + hit.float() * .7 + success.float() * 2.5
    score += hit.float() * (2.8 * lateral.clamp(-.10, .13) - 2.5 * (speed_peak - .40).clamp_min(0.))
    if motion.dynamic:
        score += hit.float() * (7. * distance.clamp(0., .14) + 2. * speed_peak.clamp(0., .28)
                                + 9. * rebound.clamp(0., .07)
                                + 9. * rebound_up.clamp(0., .065)
                                + .35 * tip_speed_peak.clamp(0., .67)
                                - 2.4 * (contact_time - .14).clamp_min(0.))
    arm_travel = torch.rad2deg((arm_max - arm_min).mean(dim=-1))
    score -= (~safe).float() * 3
    result = dict(
        score=score, success=success, tail_hit=hit, non_tail_hit=other_hit, appendage_floor=floor,
        safe=safe, upright_end=end_stable, distance_m=distance, lateral_m=lateral, peak_ball_speed_m_s=speed_peak,
        max_tilt_deg=max_tilt, min_gap_m=min_gap, initial_gap_m=initial_gap, pre_displacement_m=pre_displacement,
        tip_min=tip_min, tip_max=tip_max, peak_tail_contact_n=hit_peak, contact_time_s=contact_time,
        contact_bursts=contact_bursts, initial_ball_position_m=initial, initial_trunk_position_m=start_robot,
        contact_triggered=motion.contact_time.isfinite(), peak_tip_speed_m_s=tip_speed_peak,
        trunk_yaw_travel_deg=torch.rad2deg(yaw_max - yaw_min), tail_rebound_m=rebound,
        shoulder_travel_deg=arm_travel,
        tail_rebound_up_m=rebound_up,
        first_touch_time_s=first_touch_time,
        reaction_trigger_time_s=motion.contact_time.masked_fill(motion.contact_time.isinf(), -1.),
    )
    output = {name: value.cpu().numpy() for name, value in result.items()}
    assert all(np.isfinite(value).all() for value in output.values())
    return output


def summary(data):
    success = data["success"]
    return dict(
        trials=len(success), successes=int(success.sum()),
        tail_hits=int(data["tail_hit"].sum()), settled_upright=int(data["upright_end"].sum()),
        non_tail_hits=int(data["non_tail_hit"].sum()), appendage_floor_hits=int(data["appendage_floor"].sum()),
        ball_moved_before_swing=int((data["pre_displacement_m"] >= .006).sum()),
        median_ball_travel_m=float(np.median(data["distance_m"])),
        median_ball_peak_speed_m_s=float(np.median(data["peak_ball_speed_m_s"])),
        max_trunk_tilt_deg=float(data["max_tilt_deg"].max()),
        median_tail_contact_time_s=float(np.median(data["contact_time_s"])),
        median_tail_contact_bursts=float(np.median(data["contact_bursts"])),
        contact_triggered_trials=int(data["contact_triggered"].sum()),
        median_peak_tip_speed_m_s=float(np.median(data["peak_tip_speed_m_s"])),
        median_trunk_yaw_travel_deg=float(np.median(data["trunk_yaw_travel_deg"])),
        median_tail_rebound_m=float(np.median(data["tail_rebound_m"])),
        median_shoulder_travel_deg=float(np.median(data["shoulder_travel_deg"])),
        median_tail_rebound_up_m=float(np.median(data["tail_rebound_up_m"])),
        median_tip_vertical_range_m=float(np.median(data["tip_max"][:, 2] - data["tip_min"][:, 2])),
    )


def optimize(args):
    rng = np.random.default_rng(args.seed)
    folder = args.output
    env, actor = load_env(args.worlds, args.seed, args.ball_offset, args.noise, args.stand)
    try:
        population = args.worlds // args.repeats
        mu, sigma = START.copy(), np.array([.43, .42, .50, .14])
        low, high = LOW.copy(), HIGH.copy()
        if args.dynamic:
            mu, sigma = DYNAMIC_START.copy(), DYNAMIC_SPREAD.copy()
            low, high = DYNAMIC_LOW, DYNAMIC_HIGH
            if args.initial_policy is not None:
                initial = np.array(json.loads(args.initial_policy.read_text())["parameters"])
                mu[:len(initial)] = initial
                mu = np.clip(mu, low, high)
        elif args.initial_policy is not None:
            mu = np.array(json.loads(args.initial_policy.read_text())["parameters"])
            sigma = np.array([.18, .27, .23, .11])
            # Preserve a visible backswing opposite the successful strike direction.
            low[1], high[2] = .25, -.35
        seed_parameters = incumbent = mu.copy()
        best_score = -np.inf
        records = []
        for update in range(args.iterations):
            candidates = np.clip(rng.normal(mu, sigma, (population, len(mu))), low, high)
            candidates[:3] = (incumbent, mu, seed_parameters)
            if not args.dynamic and args.initial_policy is None and update < 2:
                candidates[3:7] = [[p, -y, y, .23] for p in (-.78, .78) for y in (.80, -.80)]
            data = rollout(env, actor, np.repeat(candidates, args.repeats, axis=0))
            values = data["score"].reshape(population, args.repeats)
            scores = values.mean(1) + .35 * values.min(1)
            order = np.argsort(scores)[::-1]
            selected = candidates[order[:max(4, population // 4)]]
            mu = .28 * mu + .72 * selected.mean(0)
            sigma = np.maximum(.018, .3 * sigma + .7 * selected.std(0))
            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                incumbent = candidates[order[0]].copy()
            trial = {name: value.reshape(population, args.repeats, *value.shape[1:])[order[0]]
                     for name, value in data.items()}
            record = {"iteration": update + 1, **summary(trial), "population": summary(data),
                      "parameters": candidates[order[0]].tolist(), "mean_score": float(scores[order[0]])}
            records.append(record)
            save_json(folder / "progress.json", records)
            preview = {"iteration": update + 1, "parameters": incumbent.tolist(),
                       "offset": list(args.ball_offset), "phase": "training"}
            save_json(folder / "live.json", preview)
            if args.live is not None:
                save_json(args.live, preview)
            if update == 0:
                np.savez_compressed(folder / "probe.npz", candidates=candidates, **data)
            print(json.dumps(record), flush=True)
        save_json(folder / "policy.json", {"parameters": incumbent.tolist(), "offset": list(args.ball_offset),
                                           "iterations": args.iterations, "algorithm": "cross-entropy method",
                                           "style": "dynamic" if args.dynamic else "gentle",
                                           "stand_checkpoint": str(args.stand.resolve())})
    finally:
        env.close()


def verify(args):
    learn = json.loads(args.policy.read_text())
    params = np.tile(learn["parameters"], (args.worlds, 1))
    if args.control:
        params[:, 1:3] = 0.
    checkpoint = Path(learn["stand_checkpoint"])
    offset = list(learn["offset"])
    if args.miss_control:
        offset[1] += math.copysign(.17, offset[1])
    env, actor = load_env(args.worlds, args.seed, offset, args.noise, checkpoint, args.video)
    try:
        if args.video:
            env.unwrapped._offline_renderer._opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = True
            with imageio.get_writer(args.output / "tail_ball.mp4", fps=25, quality=8) as video:
                data = rollout(env, actor, params, video)
        else:
            data = rollout(env, actor, params)
        np.savez_compressed(args.output / "trials.npz", **data)
        result = {**summary(data), "seed": args.seed, "ball_xy_variation_m": args.noise,
                  "yaw_neutral_control": args.control, "ball_out_of_reach_control": args.miss_control}
        save_json(args.output / "results.json", result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stand", type=Path, default=STAND)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ball-offset", nargs=2, type=float, default=BALL_OFFSET)
    parser.add_argument("--noise", type=float, default=.004)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--initial-policy", type=Path)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--miss-control", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    if args.worlds < 1 or args.repeats < 1 or args.iterations < 1:
        parser.error("Positive counts required")
    if not np.isfinite(args.ball_offset).all() or not math.isfinite(args.noise) or args.noise < 0.:
        parser.error("Ball placement must be finite and noise nonnegative")
    if (args.control or args.miss_control) and args.policy is None:
        parser.error("Control verification requires a learned policy")
    if args.policy is None and (args.worlds % args.repeats or args.worlds // args.repeats < 8):
        parser.error("Choose at least eight candidates with equal repeats per candidate")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    if args.policy is None:
        optimize(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
