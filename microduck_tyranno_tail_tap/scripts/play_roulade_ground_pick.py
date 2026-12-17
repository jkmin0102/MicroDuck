"""Roll, optionally walk, perform one GroundPick, then hold: frozen-policy sequence.

No training, automatic resets, teleportation, or action smoothing. Each actor
retains its own normalizer and observation-delay distribution. --headless
evaluates the same controller as the initially paused browser viewer.

Add --walk for a 3-second, 0.2 m/s commanded walk between roulade and GroundPick.
The walking policy holds zero command before and after walking; measured quiet
standing gates both transitions. --walk-speed and --walk-seconds set the command.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch
from tensordict import TensorDict
import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer
from roulade_ground_pick_switch import RouladeGroundPickSwitch, SequenceConfig

ROOT = Path(__file__).resolve().parents[1]
ROLL_TASK = "Mjlab-Roulade-Flat-MicroDuck"
PICK_TASK = "Mjlab-GroundPick-Flat-MicroDuck"
ROLL = ROOT / "logs/rsl_rl/microduck_roulade/2026-11-04_23-05-07_roulade_5000/model_4999.pt"
PICK = ROOT / "logs/rsl_rl/ground_pick/2026-11-04_20-09-54_ground_pick_5000/model_4999.pt"
WALK_TASK = "Mjlab-VelStand-Flat-MicroDuck"
WALK = ROOT / "logs/rsl_rl/velstand/2026-10-17_17-07-40_velstand/model_4999.pt"
RECOVERY_TASK = "Mjlab-RecoverySupine-Flat-MicroDuck"
SIT_TASK = "Mjlab-SitStand-Flat-MicroDuck"
RECOVERY = ROOT / "logs/rsl_rl/microduck_recovery_supine/batch_22RxL3GA/seed_42/model_4999.pt"
SITSTAND = ROOT / "logs/imported_policies/sitstand_665ae4eb/alpha_sitstand.onnx"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_cfg(n, seed, counter, walking=False, full_sequence=False):
    cfg, gp = load_env_cfg(ROLL_TASK), load_env_cfg(PICK_TASK)
    assert cfg.actions == gp.actions
    assert cfg.scene.entities["robot"].init_state == gp.scene.entities["robot"].init_state
    assert list(cfg.observations["actor"].terms) == list(gp.observations["actor"].terms)
    # Each actor's sensors keep their trained delay/noise configuration.
    cfg.observations["ground_actor"] = deepcopy(gp.observations["actor"])
    if walking:
        walk = load_env_cfg(WALK_TASK)
        assert cfg.actions == walk.actions
        assert cfg.scene.entities["robot"].init_state == walk.scene.entities["robot"].init_state
        assert list(cfg.observations["actor"].terms) == list(walk.observations["actor"].terms)
        cfg.observations["walk_actor"] = deepcopy(walk.observations["actor"])
        # Roulade has no head/body command managers. Their actor slots are
        # explicitly zero throughout this sequence, as on the walking runtime.
        for name in ("head_command", "body_command"):
            cfg.observations["walk_actor"].terms[name] = deepcopy(cfg.observations["actor"].terms[name])
    cfg.scene.sensors += tuple(s for s in gp.scene.sensors if s.name == "head_impact_contact")
    cfg.seed, cfg.scene.num_envs = seed, n
    cfg.auto_reset, cfg.terminations = False, {}
    cfg.events = {k: v for k, v in cfg.events.items() if v is None or v.mode != "interval"}
    cfg.events["set_roulade_state"].params.update(standing_prob=1., midroll_prob=0.)
    if full_sequence:
        recovery = load_env_cfg(RECOVERY_TASK)
        sit = load_env_cfg(SIT_TASK)
        for key, source in (("recovery_actor", recovery), ("sit_actor", sit)):
            assert cfg.actions == source.actions
            assert cfg.scene.entities["robot"].init_state == source.scene.entities["robot"].init_state
            assert list(cfg.observations["actor"].terms) == list(source.observations["actor"].terms)
            cfg.observations[key] = deepcopy(source.observations["actor"])
            for name in ("head_command", "body_command"):
                cfg.observations[key].terms[name] = deepcopy(cfg.observations["actor"].terms[name])
        cfg.events["set_roulade_state"] = deepcopy(recovery.events["set_ground_state"])
        cfg.events["set_roulade_state"].params.update(
            face_down_prob=0., face_up_prob=1., sitting_prob=0., standing_prob=0.,
            face_up_roll_min=0., face_up_roll_max=0., face_up_flat_prob=1.,
            prone_z_min=.08, prone_z_max=.08)
    cfg.curriculum.pop("roulade_spawn_mix", None)
    for term in cfg.curriculum.values():
        for key, stages in list(term.params.items()):
            if isinstance(stages, list) and stages and all(isinstance(s, dict) and "step" in s for s in stages):
                applicable = [s for s in stages if counter > s["step"]]
                term.params[key] = [{**(applicable[-1] if applicable else stages[0]), "step": -1}]
    cmd = cfg.commands["twist"]
    cmd.ranges.lin_vel_x = cmd.ranges.lin_vel_y = cmd.ranges.ang_vel_z = (0., 0.)
    cmd.debug_vis = False
    cfg.viewer.width, cfg.viewer.height = 640, 480
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = .7, -15., 130.
    cfg.viewer.max_extra_envs = 0
    return cfg


def load_actors(env, roll_path, pick_path):
    cfg = load_rl_cfg(ROLL_TASK)
    # Training symmetry machinery is unnecessary for frozen inference.
    cfg.algorithm.symmetry_cfg = None
    runner = load_runner_cls(ROLL_TASK)(env, asdict(cfg), device=env.device)
    runner.load(str(roll_path), load_cfg={"actor": True}, strict=True, map_location=env.device)
    roll = runner.get_inference_policy(device=env.device)
    pick = deepcopy(roll)
    saved = torch.load(pick_path, weights_only=False, map_location=env.device)
    pick.load_state_dict(saved["actor_state_dict"], strict=True)
    for actor in (roll, pick):
        actor.eval(); actor.requires_grad_(False)
    return roll, pick


class OnnxActor:
    """Run the published graph including its baked normalizer, without conversion."""
    def __init__(self, path, raw):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        assert self.input.shape[-1] == 61 and self.session.get_outputs()[0].shape[-1] == 14
        term = next(iter(raw.action_manager._terms.values()))
        meta = self.session.get_modelmeta().custom_metadata_map
        assert meta["joint_names"].split(",") == term.target_names
        assert float(meta["action_scale"]) == term.scale == 1.
        home = np.fromstring(meta["default_joint_pos"], sep=",")
        assert np.allclose(home, term.offset[0].cpu().numpy(), atol=.0006)

    def state_dict(self):
        return {}  # Immutable graph; file hash checked before and after execution.

    def __call__(self, obs):
        inputs = obs["actor"].cpu().numpy()
        if isinstance(self.input.shape[0], int) and self.input.shape[0] == 1:
            output = np.concatenate([self.session.run(None, {self.input.name: row[None]})[0] for row in inputs])
        else:
            output = self.session.run(None, {self.input.name: inputs})[0]
        return torch.from_numpy(output).to(obs["actor"].device)


class SequencePolicy:
    def __init__(self, raw, roll, pick, output, walk=None, switch_cfg=SequenceConfig(), recovery=None, sitstand=None):
        self.raw, self.roll, self.pick, self.output = raw, roll, pick, output
        self.walk = walk
        self.actors = (roll, pick) if walk is None else (roll, pick, walk)
        self.recovery, self.sitstand = recovery, sitstand
        if (walk is not None) != (switch_cfg.walk_duration_s > 0):
            raise ValueError("Walking actor and positive walking duration must be provided together")
        switch_class = RouladeGroundPickSwitch
        if recovery is not None:
            from full_sequence_switch import FullSequenceSwitch
            if sitstand is None or walk is None:
                raise ValueError("Full sequence requires recovery, sitstand, and walking actors")
            switch_class = FullSequenceSwitch
            self.actors += (recovery, sitstand)
        self.switch = switch_class(raw.num_envs, raw.device, raw.step_dt, switch_cfg)
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.switch.reset()
        if self.recovery is not None:
            from mjlab_microduck.tasks import mdp
            mdp._roulade_state(self.raw)
            for name in ("_roulade_accum", "_roulade_max", "_roulade_paid", "_roulade_head_latch"):
                getattr(self.raw, name).zero_()
        self.step = 0
        self.phase = torch.zeros(self.raw.num_envs, device=self.raw.device)
        self.previous_action = None
        self.enter_time = torch.full_like(self.phase, -1.)
        self.walk_enter_time = torch.full_like(self.phase, -1.)
        self.walk_command = torch.zeros_like(self.phase)
        self.transitions = []

    def state(self):
        robot = self.raw.scene["robot"]
        return (robot.data.root_link_pos_w[:, 2],
                torch.rad2deg(torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1))),
                robot.data.root_link_ang_vel_b.norm(dim=-1),
                (self.raw.scene.sensors["feet_ground_contact"].data.found.reshape(self.raw.num_envs, -1) > 0).all(-1))

    @torch.inference_mode()
    def __call__(self, obs):
        if not torch.isfinite(self.raw.sim.data.qpos).all() or not torch.isfinite(self.raw.sim.data.qvel).all():
            raise RuntimeError("Nonfinite physics; sequence stopped without resetting")
        height, tilt, speed, feet = self.state()
        before = self.switch.mode.clone()
        extra = {}
        if self.recovery is not None:
            ids, _ = self.raw.scene["robot"].find_joints(("left_knee", "right_knee"))
            extra["knee_flexion"] = self.raw.scene["robot"].data.joint_pos[:, ids].abs().min(dim=-1).values
        self.phase, enter = self.switch.update(torch.rad2deg(self.raw._roulade_max),
                                              self.raw._roulade_head_latch, height, tilt, speed, feet,
                                              self.raw.scene["robot"].data.joint_vel.square().mean(-1).sqrt(),
                                              self.raw.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=-1), **extra)
        if self.recovery is not None:
            # Clear only maneuver bookkeeping at the actual start of roulade.
            # Recovery rotations must never count as the requested forward roll.
            ids = self.switch.roll_started
            for name in ("_roulade_accum", "_roulade_max", "_roulade_paid", "_roulade_head_latch"):
                getattr(self.raw, name)[ids] = 0
        self.enter_time[enter] = self.step * self.raw.step_dt
        self.walk_enter_time[(before != self.switch.WALK) & (self.switch.mode == self.switch.WALK)] = self.step * self.raw.step_dt
        self.walk_command = (self.switch.mode == self.switch.WALK).float() * self.switch.cfg.walk_speed_m_s
        roll_obs, gp_obs = obs["actor"].clone(), obs["ground_actor"].clone()
        assert roll_obs.shape[-1] == gp_obs.shape[-1] == 61
        roll_obs[:, 48:] = 0.
        gp_obs[:, 48:] = 0.
        gp_obs[:, 48] = torch.cos(2 * torch.pi * self.phase)
        gp_obs[:, 49] = torch.sin(2 * torch.pi * self.phase)
        rolling = self.switch.mode == self.switch.ROLL
        walking = ((self.switch.mode == self.switch.WALK_READY) | (self.switch.mode == self.switch.WALK)
                   | (self.switch.mode == self.switch.STOP))
        actions = torch.empty((self.raw.num_envs, 14), device=self.raw.device)
        # Never pass phase commands through the roulade normalizer.
        prefix = torch.zeros_like(rolling) if self.recovery is None else self.switch.mode >= self.switch.RECOVER
        routes = [(rolling, self.roll, roll_obs), (~rolling & ~walking & ~prefix, self.pick, gp_obs)]
        if self.walk is not None:
            walk_obs = obs["walk_actor"].clone()
            assert walk_obs.shape[-1] == 61
            walk_obs[:, 48:] = 0.
            walk_obs[:, 48] = self.walk_command
            routes.append((walking, self.walk, walk_obs))
        if self.recovery is not None:
            recovery_obs, sit_obs = obs["recovery_actor"].clone(), obs["sit_actor"].clone()
            assert recovery_obs.shape[-1] == sit_obs.shape[-1] == 61
            recovery_obs[:, 48:] = sit_obs[:, 48:] = 0.
            sit_obs[:, 48] = (self.switch.mode == self.switch.SIT).float()
            recovering = self.switch.mode == self.switch.RECOVER
            routes.extend(((recovering, self.recovery, recovery_obs), (prefix & ~recovering, self.sitstand, sit_obs)))
        for mask, actor, inputs in routes:
            if mask.any():
                actions[mask] = actor(TensorDict({"actor": inputs[mask]}, batch_size=[int(mask.sum())]))
        assert torch.isfinite(actions).all()
        for i in (before != self.switch.mode).nonzero().flatten().tolist():
            rec = {"env": i, "time_s": self.step * self.raw.step_dt,
                   "from": self.switch.NAMES[int(before[i])], "to": self.switch.NAMES[int(self.switch.mode[i])],
                   "height_m": float(height[i]), "tilt_deg": float(tilt[i]), "ang_speed": float(speed[i]),
                   "roll_progress_deg": float(torch.rad2deg(self.raw._roulade_max[i])),
                  "head_latch": bool(self.raw._roulade_head_latch[i]), "both_feet": bool(feet[i]),
                   "horizontal_speed_m_s": float(self.raw.scene["robot"].data.root_link_lin_vel_b[i, :2].norm()),
                   "walk_command_m_s": float(self.walk_command[i]),
                   "action_jump_rms": None if self.previous_action is None else float((actions[i] - self.previous_action[i]).square().mean().sqrt())}
            self.transitions.append(rec)
            with (self.output / "transitions.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if self.raw.num_envs == 1:
                print("TRANSITION", json.dumps(rec), flush=True)
        self.previous_action = actions.clone()
        self.step += 1
        return actions


class SequenceViewer(ViserPlayViewer):
    def setup(self):
        self.pause()
        super().setup()
        title = ("Rise → sit/stand → roll → walk → ground pick" if self.policy.recovery is not None else
                 "Roll → walk → ground pick" if self.policy.walk is not None else "Roll → stand → ground pick")
        with self._server.gui.add_folder(title):
            self._stage = self._server.gui.add_text("Stage", initial_value=self.policy.switch.NAMES[int(self.policy.switch.mode[0])], disabled=True)
            self._phase = self._server.gui.add_text("GroundPick progress", initial_value="0%", disabled=True)
            self._walk_command = self._server.gui.add_text("Walking command", initial_value="0.00 m/s", disabled=True)
            self._server.gui.add_markdown("Press Play. One sequence, then stand. Reset Environment restarts. No automatic resets.")

    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        if hasattr(self, "_stage"):
            self._stage.value = self.policy.switch.NAMES[int(self.policy.switch.mode[0])]
            mode = int(self.policy.switch.mode[0])
            self._walk_command.value = f"{float(self.policy.walk_command[0]):.2f} m/s"
            self._phase.value = ("100% — standing" if mode == self.policy.switch.HOLD else
                                 "Preparing" if mode == self.policy.switch.SETTLE else
                                 f"{float(self.policy.phase[0])*100:.1f}%")

    def _handle_gui_reset(self, all_envs):
        super()._handle_gui_reset(all_envs)
        self.policy.reset()

    def reset_environment(self):
        super().reset_environment()
        self.policy.reset()


@torch.inference_mode()
def evaluate(env, policy, args):
    raw, n, dt = env.unwrapped, env.num_envs, env.unwrapped.step_dt
    obs, _ = env.reset(); policy.reset()
    robot = raw.scene["robot"]
    mouth = int(robot.find_sites(["mouth_tip"])[0][0])
    norms = [{k: v.clone() for k, v in a.state_dict().items() if "normalizer" in k} for a in policy.actors]
    records = {k: [] for k in ("qpos", "mode", "phase", "height", "tilt", "mouth_z", "head_force", "roll_progress", "head_latch", "ang_speed", "both_feet", "forward_speed", "walk_command")}
    held = torch.zeros(n, device=raw.device)
    min_mouth = torch.full_like(held, float("inf"))
    max_force = torch.zeros_like(held)
    returned = torch.zeros(n, device=raw.device, dtype=torch.bool)
    walk_distance = torch.zeros_like(held)
    walk_time = torch.zeros_like(held)
    walk_fell = torch.zeros_like(returned)
    writer = None
    if args.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(args.output / "world_000.mp4", fps=25, quality=8)
    try:
        for step in range(round(args.seconds / dt)):
            obs, _, done, _ = env.step(policy(obs))
            assert not done.any() and torch.all(raw.episode_length_buf == step + 1)
            z, tilt, speed, feet = policy.state()
            mouth_z = robot.data.site_pos_w[:, mouth, 2]
            force = raw.scene.sensors["head_impact_contact"].data.force.sum(1).norm(dim=-1)
            picking = policy.switch.mode == policy.switch.PICK
            walking = policy.switch.mode == policy.switch.WALK
            forward_speed = robot.data.root_link_lin_vel_b[:, 0]
            walk_distance += torch.where(walking, forward_speed * dt, 0.)
            walk_time += walking.float() * dt
            walk_stages = ((policy.switch.mode == policy.switch.WALK_READY) | walking | (policy.switch.mode == policy.switch.STOP))
            walk_fell |= walk_stages & ((z < .07) | (tilt > 45.))
            after = (policy.switch.mode != policy.switch.ROLL) & (policy.switch.mode <= policy.switch.STOP)
            down = picking & (policy.phase <= .425)
            min_mouth = torch.where(down, torch.minimum(min_mouth, mouth_z), min_mouth)
            max_force = torch.where(after, torch.maximum(max_force, force), max_force)
            stable = (z >= .10) & (tilt <= 20) & (speed <= 1.5) & feet
            held = torch.where((policy.switch.mode == policy.switch.HOLD) & stable, held + dt, 0.)
            returned |= held >= 1. - 1e-5
            vals = (raw.sim.data.qpos, policy.switch.mode, policy.phase, z, tilt, mouth_z, force,
                    torch.rad2deg(raw._roulade_max), raw._roulade_head_latch, speed, feet, forward_speed, policy.walk_command)
            for key, val in zip(records, vals):
                records[key].append(val.cpu().numpy().copy())
            if writer is not None and step % 2 == 0:
                writer.append_data(raw.render())
            if (step + 1) % 250 == 0:
                print(f"PROGRESS {dt*(step+1):.1f}s: entered={int((policy.enter_time>=0).sum())}/{n}, returned={int(returned.sum())}/{n}", flush=True)
    finally:
        if writer is not None:
            writer.close()
    assert all(torch.equal(v, a.state_dict()[k]) for a, norm in zip(policy.actors, norms) for k, v in norm.items())
    np.savez_compressed(args.output / "trajectories.npz", **{k: np.stack(v) for k, v in records.items()})
    entered = policy.enter_time >= 0
    reached = (min_mouth <= .03) & (min_mouth >= -.002)
    final_stand = held >= 1. - 1e-5
    success = entered & returned & reached & (max_force <= 1.) & final_stand
    walked = (walk_time >= policy.switch.cfg.walk_duration_s - 1e-4) & (walk_distance >= policy.switch.cfg.walk_speed_m_s * policy.switch.cfg.walk_duration_s * .5) & ~walk_fell
    if policy.walk is not None:
        success &= walked
    result = {"trials": n, "seconds": args.seconds, "entered_ground_pick": int(entered.sum()),
              "completed_4s_ground_pick": int((policy.switch.mode == policy.switch.HOLD).sum()),
              "returned_stable_1s": int(returned.sum()), "final_stable_1s": int(final_stand.sum()),
              "reached_3cm": int(reached.sum()), "ground_pick_head_force_above_1N": int((max_force > 1.).sum()),
              "sequence_success": int(success.sum()), "normalizers_unchanged": True,
              "worlds": [{"env": i, "entered_at_s": float(policy.enter_time[i]),
                          "minimum_mouth_z": float(min_mouth[i]) if entered[i] else None,
                          "gp_peak_head_force_n": float(max_force[i]), "final_stable": bool(final_stand[i]),
                          "success": bool(success[i]), "final_roll_progress_deg": float(torch.rad2deg(raw._roulade_max[i])),
                          "head_latch": bool(raw._roulade_head_latch[i])} for i in range(n)]}
    if policy.walk is not None:
        result.update(entered_walk=int((policy.walk_enter_time >= 0).sum()),
                      completed_walk=int((walk_time >= policy.switch.cfg.walk_duration_s - 1e-4).sum()),
                      walked_without_fall=int(walked.sum()), walk_falls=int(walk_fell.sum()),
                      walk_success_criterion="Full duration, body-forward integrated distance >= 50% of commanded distance, no z<0.07m or tilt>45deg in walking stages")
        for i, world in enumerate(result["worlds"]):
            world.update(walk_entered_at_s=float(policy.walk_enter_time[i]),
                         walk_distance_m=float(walk_distance[i]), walk_time_s=float(walk_time[i]),
                         walk_mean_forward_speed_m_s=float(walk_distance[i] / walk_time[i]) if walk_time[i] > 0 else None,
                         walk_fell=bool(walk_fell[i]), walked=bool(walked[i]))
    if policy.recovery is not None:
        stages = {name: sorted({t["env"] for t in policy.transitions if t["to"] == name})
                  for name in ("SIT_READY", "SIT", "RISE", "ROLL")}
        result["prefix_completed"] = {name: len(ids) for name, ids in stages.items()}
        result["prefix_definition"] = {"SIT_READY": "Recovered from initial supine pose",
                                       "SIT": "Started sit command", "RISE": "Confirmed seated, started stand command",
                                       "ROLL": "Confirmed standing after sitting, started roulade"}
    (args.output / "results.json").write_text(json.dumps(result, indent=2))
    print("RESULT", json.dumps({k: v for k, v in result.items() if k != "worlds"}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roll-checkpoint", type=Path, default=ROLL)
    p.add_argument("--pick-checkpoint", type=Path, default=PICK)
    p.add_argument("--walk", action="store_true", help="Insert VelStand walking and a measured stop before GroundPick")
    p.add_argument("--full-sequence", action="store_true",
                   help="Start supine, recover, sit/stand with the published policy, then roll/walk/GroundPick")
    p.add_argument("--recovery-checkpoint", type=Path, default=RECOVERY)
    p.add_argument("--sitstand-onnx", type=Path, default=SITSTAND)
    p.add_argument("--walk-checkpoint", type=Path, default=WALK)
    p.add_argument("--walk-seconds", type=float, default=3.)
    p.add_argument("--walk-speed", type=float, default=.2)
    p.add_argument("--stand-hold-seconds", type=float, default=.5,
                   help="Continuous stable-state confirmation at each transition")
    p.add_argument("--preparation-seconds", type=float, default=1.,
                   help="Minimum GroundPick standing preparation before descent")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--viewer-smoke", action="store_true")
    p.add_argument("--port", type=int, help="Explicit Viser port for a stable viewer URL")
    p.add_argument("--video", action="store_true")
    p.add_argument("--num-envs", type=int, default=100)
    p.add_argument("--seconds", type=float, help="Evaluation duration (default: 22 with walking, otherwise 15)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        p.error("Port must be between 1 and 65535")
    args.walk |= args.full_sequence
    args.seconds = args.seconds if args.seconds is not None else (35. if args.full_sequence else 22. if args.walk else 15.)
    if args.num_envs < 1 or args.seconds <= 0 or (args.headless and args.viewer_smoke):
        p.error("Invalid count, duration, or mode")
    if args.walk and (not np.isfinite(args.walk_seconds) or args.walk_seconds <= 0 or not np.isfinite(args.walk_speed) or args.walk_speed <= 0):
        p.error("Walking duration and speed must be finite and positive")
    if any(not np.isfinite(v) or v <= 0 for v in (args.stand_hold_seconds, args.preparation_seconds)):
        p.error("Confirmation and preparation durations must be finite and positive")
    paths = (args.roll_checkpoint, args.pick_checkpoint) + ((args.walk_checkpoint,) if args.walk else ())
    if args.full_sequence:
        paths += (args.recovery_checkpoint, args.sitstand_onnx)
    for path in paths:
        if not path.is_file():
            p.error(f"Missing checkpoint: {path}")
    folder = "logs/full_skill_sequence" if args.full_sequence else "logs/roulade_walk_ground_pick" if args.walk else "logs/roulade_ground_pick"
    args.output = args.output or ROOT / folder / datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {str(path): sha256(path) for path in paths}
    saved = torch.load(args.roll_checkpoint, map_location="cpu", weights_only=False)
    counter = int(saved["infos"]["env_state"]["common_step_counter"])
    configure_torch_backends()
    cfg = make_cfg(args.num_envs if args.headless else 1, args.seed, counter, args.walk, args.full_sequence)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array" if args.video else None)
    env = RslRlVecEnvWrapper(raw, clip_actions=load_rl_cfg(ROLL_TASK).clip_actions)
    try:
        actors = load_actors(env, args.roll_checkpoint, args.pick_checkpoint)
        walk = None
        if args.walk:
            walk = deepcopy(actors[0])
            walk.load_state_dict(torch.load(args.walk_checkpoint, weights_only=False, map_location=raw.device)["actor_state_dict"], strict=True)
            walk.eval(); walk.requires_grad_(False)
        switch_cfg = SequenceConfig(walk_duration_s=args.walk_seconds if args.walk else 0., walk_speed_m_s=args.walk_speed,
                                    stand_hold_s=args.stand_hold_seconds, preparation_min_s=args.preparation_seconds)
        recovery, sitstand = None, None
        if args.full_sequence:
            recovery = deepcopy(actors[0])
            recovery.load_state_dict(torch.load(args.recovery_checkpoint, weights_only=False, map_location=raw.device)["actor_state_dict"], strict=True)
            recovery.eval(); recovery.requires_grad_(False)
            sitstand = OnnxActor(args.sitstand_onnx, raw)
        policy = SequencePolicy(raw, *actors, args.output, walk=walk, switch_cfg=switch_cfg,
                                recovery=recovery, sitstand=sitstand)
        manifest = {"training": False, "auto_resets": False, "external_pushes": False,
                    "seed": args.seed, "num_envs": raw.num_envs, "counter": counter,
                    "physics": "Roulade groundcontact BAM config at source checkpoint curriculum; stays fixed across transition",
                    "observation_delay": "Separate actor groups from each task config; every actor keeps its original frozen normalizer",
                    "walk_task": WALK_TASK if args.walk else None,
                    "full_sequence": args.full_sequence,
                    "initial_state": "Flat supine, root z=0.08m, randomized yaw/joints" if args.full_sequence else "Standing",
                    "sitstand_source": str(args.sitstand_onnx) if args.full_sequence else None,
                    "controller": asdict(policy.switch.cfg), "checkpoint_sha256": hashes,
                    "contact_sampling": "50Hz, head-subtree net force across all stages after roulade",
                    "sources": {str(f): sha256(f) for f in (Path(__file__), Path(__file__).with_name("roulade_ground_pick_switch.py"))}}
        if args.full_sequence:
            source = Path(__file__).with_name("full_sequence_switch.py")
            manifest["sources"][str(source)] = sha256(source)
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        if args.headless:
            evaluate(env, policy, args)
        else:
            env.reset(); policy.reset()
            if args.port is None:
                viewer = SequenceViewer(env, policy)
            else:
                import viser
                viewer = SequenceViewer(env, policy, viser_server=viser.ViserServer(port=args.port, label="Microduck sequence"))
            if args.viewer_smoke:
                try:
                    viewer.setup()
                    assert viewer._is_paused
                    for _ in range(5):
                        assert viewer._execute_step()
                    policy.switch.mode[:] = policy.switch.HOLD
                    viewer._handle_gui_reset(True)
                    expected = policy.switch.RECOVER if args.full_sequence else policy.switch.ROLL
                    assert policy.step == 0 and policy.switch.mode.item() == expected
                    assert viewer._execute_step()
                    viewer.sync_env_to_viewer()
                    print("PASS: viewer setup, step, reset, stage display", flush=True)
                finally:
                    viewer.close()
            else:
                viewer.run()
    finally:
        env.close()
    assert all(sha256(Path(path)) == digest for path, digest in hashes.items())


if __name__ == "__main__":
    main()
