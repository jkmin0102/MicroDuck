import sys
from pathlib import Path
from types import SimpleNamespace
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_walk_tracking_env_cfg import make_walk_tracking_cfg
from play_walk_recovery import make_cfg
from train_walk_tracking import selection

def test_contract_and_reward_sign():
 c=make_walk_tracking_cfg();b=make_cfg(1,42)
 assert c.actions==b.actions and c.observations['actor']==b.observations['actor']
 assert c.scene.entities['robot']==b.scene.entities['robot']
 assert c.sim.mujoco.timestep==b.sim.mujoco.timestep and c.decimation==b.decimation
 assert c.rewards['tracking_bias'].weight<0
 assert c.events['walking_starts'].params['probability']==.25
 assert 'topple_push' not in c.events and 'random_prone_init' not in c.events
 assert c.commands['twist'].rel_world_envs==0.

def test_bias_cost_positive_for_sustained_error_and_reset():
 data=SimpleNamespace(root_link_lin_vel_b=torch.zeros(2,3),root_link_ang_vel_b=torch.zeros(2,3))
 commands=torch.tensor([[.2,0.,.6],[0.,0.,0.]])
 env=SimpleNamespace(scene={'robot':SimpleNamespace(data=data)},command_manager=SimpleNamespace(get_command=lambda _:commands),episode_length_buf=torch.zeros(2,dtype=torch.long),step_dt=.02)
 assert torch.allclose(mdp.walk_tracking_bias_cost(env),torch.tensor([.32,0.]))
 env.episode_length_buf[:]=10;data.root_link_lin_vel_b[:,0]=commands[:,0];data.root_link_ang_vel_b[:,2]=commands[:,2]
 for _ in range(300):value=mdp.walk_tracking_bias_cost(env)
 assert value[0]<.002
 env.episode_length_buf[:]=0;commands.zero_();data.root_link_lin_vel_b.zero_();data.root_link_ang_vel_b.zero_()
 assert mdp.walk_tracking_bias_cost(env).sum()==0

def test_selection_rejects_loss_of_retained_ability():
 base=dict(control_pass=36,final_task_ok=72,forward_mae=.13,yaw_mae=.2,retention={n:{'passed':12} for n in ('stand','forward','turn_left','turn_right')})
 import copy
 candidate=copy.deepcopy(base);candidate['forward_mae']=.04
 assert selection(candidate,base)[0]
 candidate['retention']['stand']['passed']=10
 assert not selection(candidate,base)[0]
