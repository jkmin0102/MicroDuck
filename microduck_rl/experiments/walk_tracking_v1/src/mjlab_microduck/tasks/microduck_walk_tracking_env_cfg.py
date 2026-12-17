"""Isolated walking fine-tune. Recovery remains a separate frozen policy."""
from copy import deepcopy
from pathlib import Path
from mjlab.managers import EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.rl import RslRlPpoAlgorithmCfg
from . import mdp
from .microduck_velstand_env_cfg import make_microduck_velstand_env_cfg, _collapse_curricula_to_final
from .microduck_velocity_env_cfg import make_microduck_velocity_env_cfg
from .microduck_recovery_env_cfg import MicroduckRecoveryRlCfg

ROOT=Path(__file__).resolve().parents[3]

def make_walk_tracking_cfg(play=False):
    cfg=make_microduck_velstand_env_cfg(play=False)
    _collapse_curricula_to_final(cfg)
    keep=set(make_microduck_velocity_env_cfg().rewards)|{'servo_impact','head_impact','trunk_impact','servo_acc_spike','servo_stall'}
    cfg.rewards={k:v for k,v in cfg.rewards.items() if k in keep}
    cfg.rewards['track_linear_velocity'].weight=3.
    cfg.rewards['tracking_bias']=RewardTermCfg(func=mdp.walk_tracking_bias_cost,weight=-4.,params={'tau_s':1.})
    cfg.curriculum={k:v for k,v in cfg.curriculum.items() if k in ('com_range','head_com_range')}
    cfg.events.pop('random_prone_init',None);cfg.events.pop('topple_push',None)
    if 'push_robot' in cfg.events:
        cfg.events['push_robot'].interval_range_s=(5.,10.)
        cfg.events['push_robot'].params['velocity_range']={'x':(-.2,.2),'y':(-.2,.2)}
    cfg.events['walking_starts']=EventTermCfg(func=mdp.reset_from_failure_bank,mode='reset',
        params={'bank_path':str(ROOT/'data/walk_starts.pt'),'probability':0. if play else .25,'joint_noise_std':.01})
    cfg.terminations={k:v for k,v in cfg.terminations.items() if k not in ('fell_over','fallen_too_long')}
    cfg.terminations['walking_fall']=TerminationTermCfg(func=mdp.fallen_too_long,
        params={'gate_z_below':.085,'gate_tilt_above_deg':45.,'max_duration_s':.10})
    cfg.episode_length_s=12.
    old=cfg.commands['twist'];cfg.commands['twist']=mdp.WalkTrackingCommandCfg(**vars(old))
    tw=cfg.commands['twist'];tw.heading_command=False;tw.rel_heading_envs=0.;tw.ranges.heading=None
    tw.rel_standing_envs=0.;tw.rel_turn_in_place_envs=0.;tw.resampling_time_range=(4.,6.)
    tw.ranges.lin_vel_x=(-.3,.3);tw.ranges.lin_vel_y=(-.15,.15);tw.ranges.ang_vel_z=(-.7,.7)
    # Neutral head/body dominates the connection task; retain small nonzero inputs.
    for name in ('head_pose','body_pose'):
        cfg.commands[name].zero_command_prob=.95
    return cfg

WalkTrackingRlCfg=deepcopy(MicroduckRecoveryRlCfg)
WalkTrackingRlCfg.algorithm=RslRlPpoAlgorithmCfg(learning_rate=1e-4,schedule='fixed',entropy_coef=.003,
    num_learning_epochs=5,num_mini_batches=4,desired_kl=.01,max_grad_norm=1.)
WalkTrackingRlCfg.experiment_name='walk_tracking_v1'
WalkTrackingRlCfg.run_name='walking_finetune'
WalkTrackingRlCfg.num_steps_per_env=24
