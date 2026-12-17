"""Inspect the best evaluated Tyranno policy in a separate, paused viewer."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import viser
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer

from evaluate_tyranno_run import RAMP, RUN_END, SETTLE
from mjlab_microduck.tasks.microduck_tyranno_run_env_cfg import TASK
from train_tyranno_run import BASELINE


class RunPolicy:
    def __init__(self, raw, runner, best_path):
        self.raw, self.runner, self.best_path = raw, runner, best_path
        self.loaded = None
        self.updates = 0
        self.speed = .4
        self.reload()

    def reload(self):
        best = json.loads(self.best_path.read_text()) if self.best_path.is_file() else {}
        checkpoint = Path(best.get("checkpoint", BASELINE / "walk.pt"))
        self.speed = float(best.get("recommended_command_m_s", .4))
        self.updates = int(best.get("updates", 0))
        if checkpoint == self.loaded:
            return
        self.runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=self.raw.device)
        self.actor = self.runner.get_inference_policy(device=self.raw.device)
        self.loaded = checkpoint

    @torch.inference_mode()
    def __call__(self, obs):
        t = int(self.raw.episode_length_buf[0]) * self.raw.step_dt
        factor = max(0., min(1., (t - SETTLE) / RAMP, (RUN_END + RAMP - t) / RAMP))
        cmd = self.raw.command_manager.get_command("twist")
        cmd.zero_()
        cmd[:, 0] = self.speed * factor
        obs["actor"][:, 48:] = 0.
        obs["actor"][:, 48] = cmd[:, 0]
        return self.actor(obs)


class RunViewer(ViserPlayViewer):
    def setup(self):
        self.pause()
        super().setup()
        with self._server.gui.add_folder("Tyranno Run"):
            self._description = self._server.gui.add_text("Policy updates", initial_value=str(self.policy.updates),
                                                          disabled=True)
            self._stats = self._server.gui.add_text("Forward / lean", initial_value="", disabled=True)
            self._server.gui.add_markdown("Play: stand, accelerate, run, then stop. Reset loads the best evaluated policy.")

    def _handle_gui_reset(self, all_envs):
        self.policy.reload()
        return super()._handle_gui_reset(all_envs)

    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        if hasattr(self, "_stats"):
            robot = self.env.unwrapped.scene["robot"]
            velocity = float(robot.data.root_link_lin_vel_b[0, 0])
            gravity = robot.data.projected_gravity_b[0]
            lean = float(torch.rad2deg(torch.atan2(gravity[0], -gravity[2])))
            self._description.value = str(self.policy.updates)
            self._stats.value = f"{velocity:+.2f} m/s / {lean:+.1f} deg"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--best", required=True, type=Path)
    p.add_argument("--port", type=int, default=8085)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    configure_torch_backends()
    cfg, agent = load_env_cfg(TASK, play=True), load_rl_cfg(TASK)
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    cfg.terminations = {}
    cfg.rewards = {}
    cfg.events = {name: event for name, event in cfg.events.items() if event is None or event.mode != "interval"}
    raw = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent), device=env.device)
        policy = RunPolicy(raw, runner, args.best)
        env.reset()
        viewer = RunViewer(env, policy, viser_server=viser.ViserServer(
            host=args.host, port=args.port, label="Microduck Tyranno Run"))
        viewer.run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
