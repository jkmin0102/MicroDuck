"""Flat-floor scene for the separate Tyranno tail motor policy."""

from copy import deepcopy
from functools import partial
import re

from mjlab.managers import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.viewer.viewer_config import ViewerConfig

from mjlab_microduck.robot.microduck_constants import MICRODUCK_BALL_CFG, get_ball_spec

from . import mdp
from .microduck_tyranno_run_env_cfg import make_microduck_tyranno_run_env_cfg


BALL_RADIUS = .050
BALL_MASS = .018
# Shifted 4 mm aft to match MOUNT = (-77 mm, 0, -14 mm) behind the rear drive pack.
BALL_OFFSET = (-.173, .064)
TAIL_BALL_GEOMS = r"spiral_tail_link_(?:[6-9]|1[0-5])_.*_collision"


def make_tap_ball_spec():
    spec = get_ball_spec()
    geom = spec.geom("ball_geom")
    geom.size = (BALL_RADIUS, 0., 0.)
    geom.rgba = (1., .29, .025, 1.)
    geom.condim = 6  # Let the toy ball roll to a natural stop.
    geom.friction = (.55, .005, .003)
    body = spec.body("ball")
    body.mass = BALL_MASS
    body.inertia = ((2 / 3) * BALL_MASS * BALL_RADIUS ** 2,) * 3
    return spec


def name_collision_geoms(factory):
    spec = factory()
    for index, geom in enumerate(spec.geoms):
        if not geom.name and (geom.contype or geom.conaffinity):
            geom.name = f"tail_tap_contact_geom_{index}"
    return spec


def make_tyranno_tail_tap_cfg(num_envs, seed, offset=BALL_OFFSET, noise=.004):
    cfg = make_microduck_tyranno_run_env_cfg(play=True)
    cfg.scene.num_envs, cfg.seed = num_envs, seed
    ball = deepcopy(MICRODUCK_BALL_CFG)
    ball.spec_fn = make_tap_ball_spec
    ball.init_state.pos = (*offset, BALL_RADIUS)
    cfg.scene.entities["ball"] = ball
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(name_collision_geoms, robot.spec_fn)
    robot_spec = robot.spec_fn()
    other = tuple(re.escape(geom.name) for geom in robot_spec.geoms
                  if (geom.contype or geom.conaffinity) and not re.fullmatch(TAIL_BALL_GEOMS, geom.name))
    cfg.scene.sensors += (
        ContactSensorCfg(
            name="tail_ball", primary=ContactMatch(mode="geom", entity="robot", pattern=TAIL_BALL_GEOMS),
            secondary=ContactMatch(mode="geom", entity="ball", pattern="ball_geom"),
            fields=("found", "force"), reduce="netforce", history_length=4,
        ),
        ContactSensorCfg(
            name="ball_other_robot", primary=ContactMatch(mode="geom", entity="robot", pattern=other),
            secondary=ContactMatch(mode="geom", entity="ball", pattern="ball_geom"),
            fields=("found", "force"), reduce="netforce", history_length=4,
        ),
    )
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 80)
    cfg.terminations, cfg.rewards, cfg.metrics = {}, {}, {}
    cfg.auto_reset = False
    cfg.events = {k: v for k, v in cfg.events.items() if v is None or v.mode != "interval"}
    root_reset = cfg.events["reset_base"].params
    root_reset["pose_range"]["yaw"] = (-.06, .06)
    for axis in ("x", "y"):
        root_reset["pose_range"][axis] = (0., 0.)
    root_reset["velocity_range"] = {}
    cfg.events["place_tap_ball"] = EventTermCfg(
        func=mdp.reset_ball_relative_to_robot,
        mode="reset",
        params={"offset": offset, "noise_xy": noise, "ball_radius": BALL_RADIUS},
    )
    twist = cfg.commands["twist"]
    twist.rel_standing_envs = 1.
    cfg.commands["head_pose"].zero_command_prob = cfg.commands["body_pose"].zero_command_prob = 1.
    cfg.viewer.width, cfg.viewer.height = 960, 720
    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
    cfg.viewer.lookat = (-.105, .035, .097)
    cfg.viewer.azimuth, cfg.viewer.elevation, cfg.viewer.distance = 241., -15., .57
    cfg.viewer.enable_shadows = False
    return cfg
