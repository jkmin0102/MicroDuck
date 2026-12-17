"""Fine-tune recovery on collected fall states in the connection-test physics."""
import math
from copy import deepcopy
from mjlab.managers import EventTermCfg
from mjlab_microduck.robot.microduck_constants import MICRODUCK_ALLCOLLISIONS_ROBOT_CFG
from . import mdp
from .microduck_recovery_env_cfg import make_microduck_recovery_env_cfg, MicroduckRecoveryRlCfg

FAILURE_PROBABILITY = .4


def make_microduck_failure_env_cfg(play=False, rough=False):
    if rough:
        raise ValueError("The collected state bank is for flat ground only")
    cfg = make_microduck_recovery_env_cfg(play=play, rough=False)
    cfg.scene.entities = {"robot": MICRODUCK_ALLCOLLISIONS_ROBOT_CFG}
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 200)
    # Of all resets: 40% bank, 25% prone, 25% supine, 5% sit, 5% stand.
    cfg.events["set_ground_state"].params.update(
        face_down_prob=5/12, face_up_prob=5/12, sitting_prob=1/12, standing_prob=1/12,
        face_up_roll_min=0., face_up_roll_max=math.pi, face_up_flat_prob=.5)
    cfg.events["failure_states"] = EventTermCfg(
        func=mdp.reset_from_failure_bank, mode="reset",
        params={"bank_path": None, "probability": 0. if play else FAILURE_PROBABILITY,
                "joint_noise_std": .02})
    return cfg


MicroduckFailureRlCfg = deepcopy(MicroduckRecoveryRlCfg)
MicroduckFailureRlCfg.experiment_name = "microduck_recovery_failure"
MicroduckFailureRlCfg.run_name = "failure_recovery"
