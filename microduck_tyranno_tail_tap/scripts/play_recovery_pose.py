"""Inspect a recovery checkpoint from one fixed pose, initially paused."""
import argparse
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / (
    "logs/rsl_rl/microduck_recovery_discovery/batch_iKu7euGb/seed_43/model_4999.pt"
)
TASK = "Mjlab-StandUp-Flat-MicroDuck"
POSES = ("face_down", "face_up", "sitting", "standing")


def make_pose_cfg(pose, num_envs, seed, face_up_roll_deg=None):
    import mjlab.tasks  # noqa: F401
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg(TASK, play=False)
    cfg.seed = seed
    cfg.scene.num_envs = num_envs
    cfg.auto_reset = False
    cfg.terminations = {}
    cfg.events = {k: v for k, v in cfg.events.items() if v is None or v.mode != "interval"}
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items()
                      if k != "ground_state_mix" and "command_name" not in v.params
                      and v.params.get("event_name") in (None, *cfg.events)}
    # Pin the final evaluation stage even on the first reset before checkpoint
    # loading. Live curricula must never replace the selected pose/zero commands.
    for term in cfg.curriculum.values():
        for key, stages in list(term.params.items()):
            if isinstance(stages, list) and stages and all(
                    isinstance(s, dict) and "step" in s for s in stages):
                term.params[key] = [{**stages[-1], "step": 0}]
    for name in POSES:
        cfg.events["set_ground_state"].params[name + "_prob"] = float(name == pose)
    if face_up_roll_deg is not None:
        angle = math.radians(face_up_roll_deg)
        cfg.events["set_ground_state"].params.update(
            face_up_roll_min=angle, face_up_roll_max=angle, face_up_flat_prob=0.)
    twist = cfg.commands["twist"]
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
        setattr(twist.ranges, name, (0., 0.))
    twist.heading_command = False
    twist.rel_standing_envs = 1.
    for name in ("head_pose", "body_pose"):
        cmd = cfg.commands[name]
        cmd.ranges = tuple((0., 0.) for _ in cmd.ranges)
        cmd.zero_command_prob = 1.
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", choices=POSES, default="face_down")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--face-up-roll-deg", type=float,
                        help="0=flat back, 90=side, 180=prone; default preserves the original +/-90 range.")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint missing: {args.checkpoint}")
    if args.num_envs < 1:
        parser.error("num-envs must be positive")
    if args.face_up_roll_deg is not None and not 0 <= args.face_up_roll_deg <= 180:
        parser.error("face-up-roll-deg must be in [0, 180]")
    import mjlab.scripts.play as play

    class PausedViewer(play.ViserPlayViewer):
        def setup(self):
            self.pause()
            super().setup()

    # Reuse the installed play loader and normalizer-aware policy inference.
    # Overrides exist only in this viewer process and never edit task defaults.
    original_cfg, original_viewer = play.load_env_cfg, play.ViserPlayViewer
    play.load_env_cfg = lambda *a, **kw: make_pose_cfg(args.pose, args.num_envs, args.seed, args.face_up_roll_deg)
    play.ViserPlayViewer = PausedViewer
    print(f"Start pose: {args.pose}. Commands: zero. Automatic pushes/resets: OFF.")
    print("Open the viewer, then press Play. Reset Environment repeats the selected pose.")
    try:
        play.run_play(TASK, play.PlayConfig(checkpoint_file=str(args.checkpoint),
                      num_envs=args.num_envs, device="cuda:0", viewer="viser"))
    finally:
        play.load_env_cfg, play.ViserPlayViewer = original_cfg, original_viewer


if __name__ == "__main__":
    main()
