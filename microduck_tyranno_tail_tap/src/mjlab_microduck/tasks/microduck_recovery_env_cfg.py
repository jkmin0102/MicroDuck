"""Experimental recovery discovery stage; advance only after pose-wise evaluation.

Inherits StandUp physics, BAM, sensor noise, 61D observations and NaN guards.
The fixed target remains a stand. No automatic iteration-based polish or body
command curriculum is allowed to outrun acquisition of the recovery skill.
This is an experiment, not a validated replacement for StandUp/VelStand.
"""
from copy import deepcopy

from .microduck_standup_env_cfg import make_microduck_standup_env_cfg, MicroduckStandUpRlCfg


DISCOVERY_MIX = {"standing_prob": .15, "sitting_prob": .20,
                 "face_down_prob": .30, "face_up_prob": .35}
ACTION_RATE_WEIGHT = -.1
BODY_ANG_VEL_WEIGHT = -.025
ZERO_COMMAND_PROB = .9


def make_microduck_recovery_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_standup_env_cfg(play=play, rough=rough)
    cfg.episode_length_s = 10.
    cfg.events.pop("push_robot", None)
    cfg.events["set_ground_state"].params.update(DISCOVERY_MIX)

    # Preserve the source policy's final physics distribution on warm start.
    # Reward and command curricula are deliberately replaced by a fixed
    # discovery stage, regardless of a checkpoint's saved step counter.
    cfg.curriculum = {k: v for k, v in cfg.curriculum.items()
                      if k in ("com_range", "head_com_range")}
    for term in cfg.curriculum.values():
        term.params["range_stages"] = [
            {**term.params["range_stages"][-1], "step": 0}
        ]
    cfg.rewards["action_rate_l2"].weight = ACTION_RATE_WEIGHT
    cfg.rewards["body_ang_vel"].weight = BODY_ANG_VEL_WEIGHT
    for name in ("arrival_damping", "joint_torque_rate_l2", "head_pose_bias",
                 "body_pose_tracking"):
        cfg.rewards[name].weight = 0.
    # Restore broad standing attractors from StandUp's discovery phase;
    # commanded body pose tracking does not replace them in this experiment.
    cfg.rewards["height_stand_sharp"].weight = 1.
    cfg.rewards["upright_sharp"].weight = 1.5
    cfg.rewards["standing_composite"].weight = 3.75

    # Retain every command slot and some nonzero samples, but make neutral
    # posture the dominant training case. Zero commands are forced only in eval.
    cfg.commands["twist"].rel_standing_envs = ZERO_COMMAND_PROB
    for name in ("head_pose", "body_pose"):
        cfg.commands[name].zero_command_prob = ZERO_COMMAND_PROB
    return cfg


MicroduckRecoveryRlCfg = deepcopy(MicroduckStandUpRlCfg)
MicroduckRecoveryRlCfg.experiment_name = "microduck_recovery_discovery"
MicroduckRecoveryRlCfg.run_name = "discovery"
MicroduckRecoveryRlCfg.max_iterations = 500
MicroduckRecoveryRlCfg.save_interval = 100
