"""Forward running on the four-cable Tyranno with the 14-joint policy contract."""

from copy import deepcopy
from types import SimpleNamespace

from mjlab.managers import CurriculumTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG
from mjlab_microduck.robot.spiral_tail import load_design
from mjlab_microduck.robot.tyranno import install_motorized_appendages

from . import mdp
from .microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg


TASK = "Mjlab-TyrannoRun-Flat-MicroDuck"
NUM_STEPS_PER_ENV = 24
BODY_LEAN_DEG = 6.
SPEED_STAGES = ((0, (.05, .24)), (300, (.08, .32)), (700, (.12, .42)), (1400, (.14, .50)))
# Realistic hardware masses: 10 g arm, 7.5 g shoulder mount (4.4 g FS0307 +
# 3.1 g bracket/screws/wire), 16 g rear electronics (4 g plate + XIAO + 5V BEC + wiring).
APPENDAGES = SimpleNamespace(style="tyranno", arm_grams=10., mount_grams=7.5, board_grams=16.)


def make_microduck_tyranno_run_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    cfg.scene.entities = {"robot": deepcopy(MICRODUCK_ALLCOLLISIONS_ROBOT_CFG)}
    names = install_motorized_appendages(cfg, APPENDAGES, load_design(2), head_collision=True)
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=tuple(name for name in names if name.startswith(("left_", "right_")))
    )
    cfg.scene.sensors += (ContactSensorCfg(
        name="tyranno_head_floor",
        primary=ContactMatch(mode="subtree", pattern="neck", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",), reduce="netforce", num_slots=1,
    ),)
    twist = cfg.commands["twist"]
    twist.heading_command = False
    twist.ranges.heading = None
    twist.rel_turn_in_place_envs = twist.rel_heading_envs = 0.
    twist.rel_standing_envs = .15
    twist.ranges.lin_vel_x = SPEED_STAGES[-1 if play else 0][1]
    twist.ranges.lin_vel_y = (-.02, .02)
    twist.ranges.ang_vel_z = (-.12, .12)
    twist.debug_vis = False
    cfg.commands["head_pose"].zero_command_prob = .8
    cfg.commands["body_pose"].zero_command_prob = .8
    for name in ("standing_envs", "head_pose_range", "body_pose_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(name, None)

    cfg.rewards["upright"] = RewardTermCfg(func=mdp.tyranno_run_balance, weight=2.,
                                           params={"angle_deg": BODY_LEAN_DEG})
    cfg.rewards["track_linear_velocity"].weight = 4.
    cfg.rewards["track_linear_velocity"].params["std"] = .16
    cfg.rewards["air_time"].weight = 1.1
    cfg.rewards["pose"].weight = .6
    cfg.rewards["foot_slip"].weight = -.18
    cfg.rewards["alternating_flight"] = RewardTermCfg(
        func=mdp.tyranno_run_alternating_flight, weight=1.7 if play else .15,
        params={"sensor_name": "feet_ground_contact", "min_speed": .22},
    )
    cfg.terminations["appendage_floor"] = TerminationTermCfg(func=mdp.tyranno_appendage_floor)

    if not play:
        cfg.events["push_robot"].interval_range_s = (5., 8.)
        cfg.events["push_robot"].params["velocity_range"] = {"x": (-.08, .08), "y": (-.06, .06)}
        cfg.curriculum["tyranno_speed"] = CurriculumTermCfg(
            func=mdp.tyranno_run_speed_curriculum,
            params={"stages": tuple((i * NUM_STEPS_PER_ENV, limits) for i, limits in SPEED_STAGES)},
        )
        cfg.curriculum["alternating_flight_weight"] = CurriculumTermCfg(
            func=mdp.reward_weight,
            params={"reward_name": "alternating_flight",
                    "weight_stages": [{"step": it * NUM_STEPS_PER_ENV, "weight": weight}
                                      for it, weight in ((0, .15), (650, .8), (1200, 1.7))]},
        )
        cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
            {"step": it * NUM_STEPS_PER_ENV, "weight": weight}
            for it, weight in ((0, -.12), (500, -.22), (1100, -.35), (2200, -.5))
        ]
    else:
        cfg.curriculum = {}
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = .52, -12., 255.
    cfg.viewer.max_extra_envs = 0
    return cfg


MicroduckTyrannoRunRlCfg = deepcopy(MicroduckRlCfg)
MicroduckTyrannoRunRlCfg.experiment_name = "tyranno_run"
MicroduckTyrannoRunRlCfg.run_name = "tyranno_run"
MicroduckTyrannoRunRlCfg.algorithm.learning_rate = 3e-4
MicroduckTyrannoRunRlCfg.algorithm.symmetry_cfg = None
MicroduckTyrannoRunRlCfg.logger = "tensorboard"
MicroduckTyrannoRunRlCfg.upload_model = False
MicroduckTyrannoRunRlCfg.save_interval = 200
MicroduckTyrannoRunRlCfg.max_iterations = 4500
