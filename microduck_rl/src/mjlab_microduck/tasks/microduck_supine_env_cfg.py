"""Supine recovery bridge, warm-started from a verified prone recovery policy.

Only spawn distribution changes from RecoveryDiscovery. Difficulty is advanced
by the launcher after a successful held-upright evaluation, not by env steps.
"""
import math
from copy import deepcopy
from .microduck_recovery_env_cfg import make_microduck_recovery_env_cfg, MicroduckRecoveryRlCfg

SUPINE_MIX = {"standing_prob": .10, "sitting_prob": .10,
              "face_down_prob": .30, "face_up_prob": .50}
BRIDGE_START_DEG = 150.
FLAT_BACK_PROB = .20  # within the 50% supine bucket: 10% of all resets


def make_microduck_supine_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_recovery_env_cfg(play=play, rough=rough)
    cfg.events["set_ground_state"].params.update(
        **SUPINE_MIX, face_up_roll_min=math.radians(BRIDGE_START_DEG),
        face_up_roll_max=math.pi, face_up_flat_prob=FLAT_BACK_PROB,
    )
    return cfg


MicroduckSupineRlCfg = deepcopy(MicroduckRecoveryRlCfg)
MicroduckSupineRlCfg.experiment_name = "microduck_recovery_supine"
MicroduckSupineRlCfg.run_name = "supine_bridge"
