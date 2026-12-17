"""Show the orange ball and replay each latest training candidate in Viser."""

import argparse
import json
import math
from pathlib import Path

import torch
import viser
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import ViserPlayViewer

from mjlab_microduck.tasks.microduck_tyranno_tail_tap_env_cfg import BALL_OFFSET
from train_tyranno_tail_tap import (
    CUE_TIME, DURATION, READY, STAND, START, TapMotion, contact_force_substeps, load_env,
)


class TapPolicy:
    def __init__(self, env, actor, live):
        self.env, self.actor, self.live = env, actor, live
        self.raw = env.unwrapped
        self.contact_sensor = self.raw.scene.sensors["tail_ball"]
        self.reload()

    def reload(self):
        spec = json.loads(self.live.read_text()) if self.live.is_file() else {}
        params = torch.as_tensor([spec.get("parameters", START.tolist())],
                                 dtype=torch.float32, device=self.env.device)
        self.motion = TapMotion(self.raw, params)
        self.iteration = spec.get("iteration", spec.get("iterations", 0))
        self.phase = spec.get("phase", "waiting for first candidate")

    @torch.inference_mode()
    def __call__(self, obs):
        t = int(self.raw.episode_length_buf[0]) * self.raw.step_dt
        if t >= DURATION + .45:
            self.reload()
            obs, _ = self.env.reset()
            t = 0.
        if self.motion.dynamic and t > READY + CUE_TIME:
            self.motion.observe_contact(t - self.raw.step_dt,
                                        contact_force_substeps(self.contact_sensor).amax(dim=-1))
        return self.motion.command(self.actor, obs, t)


class TapViewer(ViserPlayViewer):
    def setup(self):
        self.pause()
        super().setup()
        with self._server.gui.add_folder("Tyranno Tail Tap"):
            self._candidate = self._server.gui.add_text("Candidate", "", disabled=True)
            self._stage = self._server.gui.add_text("Motion", "", disabled=True)
            self._server.gui.add_markdown("Play repeats the current candidate with the orange ball. A new training candidate is loaded at the next repetition.")

    def _handle_gui_reset(self, all_envs):
        self.policy.reload()
        return super()._handle_gui_reset(all_envs)

    def sync_env_to_viewer(self):
        super().sync_env_to_viewer()
        if hasattr(self, "_candidate"):
            t = int(self.env.unwrapped.episode_length_buf[0]) * self.env.unwrapped.step_dt
            self._candidate.value = f"{self.policy.iteration} · {self.policy.phase}"
            recoil = float("inf")
            if self.policy.motion.dynamic:
                if not self.policy.motion.oracle_contact:
                    recoil = READY + CUE_TIME + float(self.policy.motion.params[0, 3]) + float(self.policy.motion.params[0, 4])
                else:
                    contact = float(self.policy.motion.contact_time[0])
                    if math.isfinite(contact):
                        recoil = min(contact + float(self.policy.motion.params[0, 4]),
                                     READY + CUE_TIME + float(self.policy.motion.params[0, 3]) + .21)
            self._stage.value = ("Ready" if t < READY else "Wind-up" if t < READY + CUE_TIME else
                                 "Recoil" if recoil <= t < recoil + .39 else
                                 "Tap" if t < READY + .98 else "Settle")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", required=True, type=Path)
    p.add_argument("--offset", nargs=2, type=float, default=BALL_OFFSET)
    p.add_argument("--stand", type=Path, default=STAND)
    p.add_argument("--port", type=int, default=8086)
    p.add_argument("--host", default="0.0.0.0")
    args = p.parse_args()
    configure_torch_backends()
    env, actor = load_env(1, 281, args.offset, .0015, args.stand)
    try:
        policy = TapPolicy(env, actor, args.live)
        env.reset()
        viewer = TapViewer(env, policy, viser_server=viser.ViserServer(
            host=args.host, port=args.port, label="Microduck Tyranno Tail Tap"))
        viewer.run()
    finally:
        env.close()


if __name__ == "__main__":
    main()
