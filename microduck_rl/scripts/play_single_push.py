"""Inspect VelStand with manual, one-shot velocity kicks in Viser."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
import mjlab.tasks  # noqa: F401 -- register task plugins
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer


TASK = "Mjlab-VelStand-Flat-MicroDuck"
ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / (
    "logs/rsl_rl/velstand/2026-10-17_17-07-40_velstand/model_4999.pt"
)


def push_once(env, speed):
    """Add one world-X velocity kick, matching the training disturbance API."""
    ids = torch.arange(env.num_envs, device=env.device)
    push_by_setting_velocity(env, ids, {"x": (speed, speed)})
    env.sim.forward()
    print(f"[Single push] world-X delta velocity = {speed:+.2f} m/s", flush=True)


class SinglePushViewer(ViserPlayViewer):
    def setup(self):
        super().setup()
        with self._server.gui.add_folder("Single push test"):
            speed = self._server.gui.add_slider(
                "World-X kick (m/s)", min=-2.0, max=2.0,
                step=0.1, initial_value=1.0,
            )
            button = self._server.gui.add_button("Push once")

            @button.on_click
            def _(_event):
                # GUI callbacks enqueue work; only the simulation thread writes state.
                self.request_action("single_push", {
                    "type": "single_push", "speed": float(speed.value),
                })

    def _handle_custom_action(self, action, payload):
        if isinstance(payload, dict) and payload.get("type") == "single_push":
            push_once(self.env.unwrapped, payload["speed"])
            return True
        return super()._handle_custom_action(action, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--smoke", action="store_true",
                        help="Run a short headless inference/push check and exit.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}")
    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 1
    # Freeze this observation setup: curricula must not restore random falls/pushes.
    cfg.curriculum = {}
    cfg.events = {name: term for name, term in cfg.events.items()
                  if term is None or term.mode != "interval"}
    cfg.events["random_prone_init"].params.update(
        prone_prob=0.0, crouch_prob=0.0, sit_prob=0.0,
        joint_random_prob=0.0, so3_prob=0.0,
    )
    cfg.terminations = {}
    cfg.auto_reset = False
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (0.2, 0.2)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (0.0, 0.0)
    twist.rel_standing_envs = 0.0
    twist.heading_command = False
    if hasattr(twist, "rel_turn_in_place_envs"):
        twist.rel_turn_in_place_envs = 0.0
    twist.ranges.heading = None
    if hasattr(twist, "rel_turn_in_place_envs"):
        twist.rel_turn_in_place_envs = 0.0
    device = "cuda:0"
    raw = ManagerBasedRlEnv(cfg=cfg, device=device)
    agent_cfg = load_rl_cfg(TASK)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
    try:
        runner_cls = load_runner_cls(TASK) or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent_cfg), device=device)
        runner.load(str(args.checkpoint), load_cfg={"actor": True},
                    strict=True, map_location=device)
        policy = runner.get_inference_policy(device=device)
        print("Forward command: 0.2 m/s. Automatic pushes and resets: OFF.", flush=True)
        if args.smoke:
            env.reset()
            with torch.inference_mode():
                for step in range(10):
                    if step == 5:
                        before = raw.scene["robot"].data.root_link_vel_w.clone()
                        push_once(raw, 1.0)
                        after = raw.scene["robot"].data.root_link_vel_w
                        assert torch.allclose(after[:, 0] - before[:, 0],
                                              torch.ones(1, device=device))
                    action = policy(env.get_observations())
                    assert torch.isfinite(action).all()
                    _, _, done, _ = env.step(action)
                    assert not done.any()
            print("PASS: checkpoint inference, one-shot kick, and 10 steps without reset.")
        else:
            SinglePushViewer(env, policy).run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
