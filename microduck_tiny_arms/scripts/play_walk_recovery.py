"""Connect frozen walking and recovery policies in one continuous simulation.

Default: paused Viser, manual one-shot kicks. --headless: reproducible battery.
No training, video recording, automatic resets, action smoothing or teleporting.
"""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer

from recovery_switch import RecoverySwitch, SwitchConfig

ROOT = Path(__file__).resolve().parents[1]
TASK = "Mjlab-VelStand-Flat-MicroDuck"
RECOVERY_TASK = "Mjlab-RecoverySupine-Flat-MicroDuck"
WALK = ROOT / "logs/rsl_rl/velstand/2026-10-17_17-07-40_velstand/model_4999.pt"
RECOVERY = ROOT / "logs/rsl_rl/microduck_recovery_supine/batch_22RxL3GA/seed_42/model_4999.pt"


def make_cfg(num_envs, seed):
    cfg = load_env_cfg(TASK, play=True)
    recovery_cfg = load_env_cfg(RECOVERY_TASK, play=True)
    # Same input/output meaning, not merely the same number of columns.
    assert cfg.actions == recovery_cfg.actions
    assert cfg.scene.entities["robot"].init_state == recovery_cfg.scene.entities["robot"].init_state
    assert cfg.observations["actor"] == recovery_cfg.observations["actor"]
    cfg.seed, cfg.scene.num_envs = seed, num_envs
    cfg.curriculum = {}
    cfg.events = {k: v for k, v in cfg.events.items() if v is None or v.mode != "interval"}
    cfg.events["random_prone_init"].params.update(
        prone_prob=0., crouch_prob=0., sit_prob=0., joint_random_prob=0., so3_prob=0.)
    cfg.terminations = {}
    cfg.auto_reset = False
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = twist.ranges.ang_vel_z = (0., 0.)
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_standing_envs = 1.
    if hasattr(twist, "rel_turn_in_place_envs"):
        twist.rel_turn_in_place_envs = 0.
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].ranges = tuple((0., 0.) for _ in cfg.commands[name].ranges)
        cfg.commands[name].zero_command_prob = 1.
    return cfg


def load_actor(env, checkpoint):
    # Both checkpoints have the same actor architecture. This inference-only
    # runner avoids constructing VelStand's training-only teacher networks.
    agent = load_rl_cfg(RECOVERY_TASK)
    runner = load_runner_cls(RECOVERY_TASK)(env, asdict(agent), device=env.device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=env.device)
    actor = runner.get_inference_policy(device=env.device)
    actor.requires_grad_(False)
    return actor


class ConnectedPolicy:
    def __init__(self, raw, walk, recovery, speed, output, switch_cfg):
        self.raw, self.walk, self.recovery = raw, walk, recovery
        self.speed, self.output = speed, output
        self.switch = RecoverySwitch(raw.num_envs, raw.device, raw.step_dt, switch_cfg)
        self.step = 0
        self.previous_action = None
        self.command = torch.zeros(raw.num_envs, device=raw.device)
        self.transitions = []

    def reset(self):
        self.switch.reset()
        self.step = 0
        self.previous_action = None
        self.command.zero_()

    def state(self):
        robot = self.raw.scene["robot"]
        return (robot.data.root_link_pos_w[:, 2],
                torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))),
                robot.data.root_link_ang_vel_b.norm(dim=1))

    def __call__(self, obs):
        if not torch.isfinite(self.raw.sim.data.qpos).all() or not torch.isfinite(self.raw.sim.data.qvel).all():
            raise RuntimeError("Non-finite simulation state; stopped without reset.")
        before = self.switch.mode.clone()
        fraction, _, _ = self.switch.update(*self.state())
        self.command = fraction * self.speed
        # Preserve each actor's own frozen normalizer. Only command columns
        # are overridden; joint observations and actually applied last actions stay.
        inputs = obs.clone()
        assert inputs["actor"].shape == (self.raw.num_envs, 61)
        inputs["actor"][:, 48:] = 0.
        inputs["actor"][:, 48] = self.command
        for name in ("twist", "head_pose", "body_pose"):
            self.raw.command_manager.get_command(name).zero_()
        self.raw.command_manager.get_command("twist")[:, 0] = self.command
        walk_action = self.walk(inputs)
        inputs["actor"][:, 48:] = 0.
        recovery_action = self.recovery(inputs)
        action = torch.where((self.switch.mode == RecoverySwitch.RECOVER)[:, None],
                             recovery_action, walk_action)
        if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite policy action; stopped without reset.")
        height, tilt, _ = self.state()
        for i in (before != self.switch.mode).nonzero().flatten().tolist():
            record = {"time_s": round(self.step * self.raw.step_dt, 3), "env": i,
                      "from": RecoverySwitch.NAMES[int(before[i])],
                      "to": RecoverySwitch.NAMES[int(self.switch.mode[i])],
                      "height_m": float(height[i]), "tilt_deg": float(tilt[i]),
                      "action_jump_rms": None if self.previous_action is None else
                      float((action[i] - self.previous_action[i]).square().mean().sqrt())}
            self.transitions.append(record)
            with (self.output / "transitions.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if self.raw.num_envs == 1:
                print("[Switch]", json.dumps(record), flush=True)
        self.previous_action = action.clone()
        self.step += 1
        return action


def kick(raw, speed, ids=None):
    if ids is None:
        ids = torch.arange(raw.num_envs, device=raw.device)
    push_by_setting_velocity(raw, ids, {"x": (speed, speed)})
    raw.sim.forward()


class ConnectedViewer(ViserPlayViewer):
    def setup(self):
        self.pause()
        super().setup()
        with self._server.gui.add_folder("Walk / recovery test"):
            self._mode_text = self._server.gui.add_text("Policy", initial_value="WALK", disabled=True)
            self._cmd_text = self._server.gui.add_text("Forward command", initial_value="0.20 m/s", disabled=True)
            self._server.gui.add_markdown("Automatic policy switching. Use these controls; Twist inputs are overridden.")
            speed = self._server.gui.add_slider("World-X kick (m/s)", min=-2., max=2., step=.1, initial_value=1.)
            button = self._server.gui.add_button("Push once")

            @button.on_click
            def _(_event):
                self.request_action("connected_push", {"type": "connected_push", "speed": float(speed.value)})

    def _handle_custom_action(self, action, payload):
        if isinstance(payload, dict) and payload.get("type") == "connected_push":
            kick(self.env.unwrapped, payload["speed"])
            with (self.policy.output / "pushes.jsonl").open("a") as f:
                f.write(json.dumps({"time_s": self.policy.step * self.env.unwrapped.step_dt,
                                    "world_x_delta_velocity": payload["speed"]}) + "\n")
            print(f"[Push once] {payload['speed']:+.2f} m/s", flush=True)
            return True
        return super()._handle_custom_action(action, payload)

    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        if hasattr(self, "_mode_text"):
            self._mode_text.value = RecoverySwitch.NAMES[int(self.policy.switch.mode[0])]
            self._cmd_text.value = f"{float(self.policy.command[0]):.2f} m/s"

    def _handle_gui_reset(self, all_envs):
        # Viser's GUI reset bypasses BaseViewer.reset_environment(). This
        # viewer has one environment, so clear its controller as well.
        super()._handle_gui_reset(all_envs)
        self.policy.reset()


def headless(env, policy, args):
    raw, n = env.unwrapped, env.num_envs
    dt = raw.step_dt
    groups = torch.arange(n, device=raw.device) % len(args.kicks)
    fell = torch.zeros(n, dtype=torch.bool, device=raw.device)
    resumed = torch.zeros_like(fell)
    walk_hold = torch.zeros(n, device=raw.device)
    window_steps = round(3. / dt)
    velocity_window = torch.zeros(window_steps, n, device=raw.device)
    velocity_sum = torch.zeros_like(walk_hold)
    moving = torch.zeros_like(fell)
    pre_velocity = torch.zeros_like(walk_hold)
    pre_samples = 0
    rows = []
    snapshots = {}
    env.reset()
    policy.reset()
    norms = [{k: v.clone() for k, v in a.state_dict().items() if "normalizer" in k}
             for a in (policy.walk, policy.recovery)]
    push_step = round(args.push_at / dt)
    with torch.no_grad():
        for step in range(round(args.seconds / dt)):
            if step == push_step:
                snapshots["pre_push_qpos"] = raw.sim.data.qpos.cpu().numpy().copy()
                for group, speed in enumerate(args.kicks):
                    if speed:
                        kick(raw, speed, (groups == group).nonzero().flatten())
            action = policy(env.get_observations())
            _, _, done, _ = env.step(action)
            assert not done.any(), "Unexpected termination"
            assert torch.all(raw.episode_length_buf == step + 1), "Unexpected reset"
            assert torch.isfinite(raw.sim.data.qpos).all()
            height, tilt, _ = policy.state()
            velocity = raw.scene["robot"].data.root_link_lin_vel_b[:, 0]
            if max(0, push_step - round(2 / dt)) <= step < push_step:
                pre_velocity += velocity
                pre_samples += 1
            if step >= push_step:
                fell |= policy.switch.mode == RecoverySwitch.RECOVER
                walking = ((policy.switch.mode == RecoverySwitch.WALK) & (height >= .10)
                           & (tilt <= 20))
                walk_hold = torch.where(walking, walk_hold + dt, 0.)
                slot = (step - push_step) % window_steps
                velocity_sum -= velocity_window[slot]
                velocity_window[slot] = velocity
                velocity_sum += velocity
                # Gait velocity oscillates through zero every stride. Require
                # stable upright walking AND positive average progress over 3s.
                moving = (walk_hold >= 3. - 1e-5) & (velocity_sum / window_steps >= .05)
                resumed |= fell & moving
            if step % 10 == 0:
                for i in range(n):
                    rows.append({"time_s": round((step + 1) * dt, 3), "env": i,
                                 "kick_m_s": args.kicks[int(groups[i])],
                                 "mode": RecoverySwitch.NAMES[int(policy.switch.mode[i])],
                                 "height_m": float(height[i]), "tilt_deg": float(tilt[i]),
                                 "vx_body_m_s": float(velocity[i]), "command_m_s": float(policy.command[i])})
    for actor, norm in zip((policy.walk, policy.recovery), norms):
        assert all(torch.equal(value, actor.state_dict()[k]) for k, value in norm.items())
    with (args.output / "trajectory.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output / "states.npz", **snapshots,
                        final_qpos=raw.sim.data.qpos.cpu().numpy(),
                        final_qvel=raw.sim.data.qvel.cpu().numpy())
    results = []
    for group, speed in enumerate(args.kicks):
        mask = groups == group
        results.append({"kick_m_s": speed, "trials": int(mask.sum()),
                        "pre_push_mean_vx": float((pre_velocity[mask] / pre_samples).mean()),
                        "entered_recovery": int(fell[mask].sum()),
                        "resumed_walk_3s": int(resumed[mask].sum()),
                        "final_walking_3s": int(moving[mask].sum()),
                        "final_mean_vx_3s": float((velocity_sum[mask] / window_steps).mean()),
                        "final_recovery": int((policy.switch.mode[mask] == RecoverySwitch.RECOVER).sum())})
    (args.output / "results.json").write_text(json.dumps(results, indent=2))
    print("RESULTS", json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk-checkpoint", type=Path, default=WALK)
    parser.add_argument("--recovery-checkpoint", type=Path, default=RECOVERY)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--viewer-smoke", action="store_true",
                        help="Check viewer setup, push and reset callbacks, then exit.")
    parser.add_argument("--num-envs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed", type=float, default=.2)
    parser.add_argument("--seconds", type=float, default=25.)
    parser.add_argument("--push-at", type=float, default=5.)
    parser.add_argument("--kicks", nargs="+", type=float, default=[0., 1., -1., 1.5, -1.5])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.headless and args.viewer_smoke:
        parser.error("Choose headless or viewer-smoke, not both")
    for p in (args.walk_checkpoint, args.recovery_checkpoint):
        if not p.is_file():
            parser.error(f"Missing checkpoint: {p}")
    if args.num_envs < len(args.kicks) or not 0 < args.push_at < args.seconds or not 0 < args.speed <= .3:
        parser.error("Need num-envs >= kick groups, 0 < push-at < seconds, 0 < speed <= .3")
    args.output = args.output or ROOT / "logs/recovery_connection" / datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output.mkdir(parents=True, exist_ok=False)
    configure_torch_backends()
    cfg = make_cfg(args.num_envs if args.headless else 1, args.seed)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=load_rl_cfg(TASK).clip_actions)
    try:
        walk, recovery = load_actor(env, args.walk_checkpoint), load_actor(env, args.recovery_checkpoint)
        switch_cfg = SwitchConfig()
        policy = ConnectedPolicy(raw, walk, recovery, args.speed, args.output, switch_cfg)
        metadata = {"task": TASK, "robot": "VelStand allcollisions (shared for both policies)",
                    "switch": asdict(switch_cfg), "automatic_resets": False,
                    "periodic_pushes": False, "training": False, "seed": args.seed,
                    "mode": "headless" if args.headless else "viewer", "speed": args.speed,
                    "num_envs": raw.num_envs, "seconds": args.seconds if args.headless else None,
                    "push_at": args.push_at if args.headless else None,
                    "kicks": args.kicks if args.headless else None,
                    "walk_success": "WALK, height >= .10m, tilt <=20deg for 3s; mean body vx >= .05m/s over those 3s",
                    "checkpoints": {name: {"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                    for name, p in (("walk", args.walk_checkpoint), ("recovery", args.recovery_checkpoint))}}
        (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2))
        print(f"Frozen policies; auto-reset OFF. Logs: {args.output}", flush=True)
        if args.headless:
            headless(env, policy, args)
        else:
            env.reset()
            viewer = ConnectedViewer(env, policy)
            if args.viewer_smoke:
                try:
                    viewer.setup()
                    assert viewer._is_paused
                    for _ in range(5):
                        assert viewer._execute_step()
                    velocity_before = raw.scene["robot"].data.root_link_vel_w.clone()
                    viewer._handle_custom_action("connected_push", {"type": "connected_push", "speed": 1.})
                    assert torch.allclose(raw.scene["robot"].data.root_link_vel_w[:, 0] - velocity_before[:, 0],
                                          torch.ones(1, device=raw.device), atol=1e-5)
                    for _ in range(5):
                        assert viewer._execute_step()
                    policy.switch.mode[:] = RecoverySwitch.RECOVER
                    viewer._handle_gui_reset(True)
                    assert policy.step == 0 and policy.switch.mode.item() == RecoverySwitch.WALK
                    assert viewer._execute_step()
                    viewer.sync_env_to_viewer()
                    print("PASS: paused viewer, policy steps, push callback, reset callback, status display.", flush=True)
                finally:
                    viewer.close()
            else:
                viewer.run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
