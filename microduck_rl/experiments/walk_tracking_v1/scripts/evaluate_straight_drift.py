"""Fixed body-forward command: measure actual world path and heading drift, not pass/fail velocity alone."""
import argparse,json,csv,math
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from evaluate_recovery_robustness import ROOT,TASK,make_cfg,load_actor,measurements,write_json
from evaluate_walk_low_pose import LowPosePolicy
from recovery_switch import SwitchConfig
from recovery_snapshot import sha256,physics_health

SOURCE=ROOT/'logs/train_20261106_023905/test'

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=180.)
 p.add_argument('--num-envs',type=int,default=1);p.add_argument('--seed',type=int,default=42)
 p.add_argument('--output',type=Path);a=p.parse_args()
 if a.seconds<10 or a.num_envs<1:p.error('Require >=10 seconds and positive environment count')
 a.output=a.output or ROOT/'logs/straight_drift'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');a.output.mkdir(parents=True,exist_ok=False)
 baseline=json.loads((SOURCE/'manifest.json').read_text())['baseline']
 for name,h in baseline['compatibility_files'].items():assert sha256(ROOT/name)==h,name
 paths={k:ROOT/v['path'] for k,v in baseline['checkpoints'].items()}
 for k,path in paths.items():assert sha256(path)==baseline['checkpoints'][k]['sha256']
 write_json(a.output/'manifest.json',dict(seconds=a.seconds,num_envs=a.num_envs,seed=a.seed,command=[.2,0,0],training=False,pushes=False,automatic_resets=False,baseline=baseline,script_sha256=sha256(Path(__file__)),heading='Unwrapped actual heading_w; positive = counterclockwise. Reference is measured at t=5s to exclude startup. Command remains body-frame forward; no heading feedback.'))
 configure_torch_backends();raw=ManagerBasedRlEnv(cfg=make_cfg(a.num_envs,a.seed),device='cuda:0')
 env=RslRlVecEnvWrapper(raw,clip_actions=load_rl_cfg(TASK).clip_actions)
 try:
  policy=LowPosePolicy(raw,load_actor(env,paths['walk']),load_actor(env,paths['recovery']),.2,a.output,SwitchConfig())
  policy.set_targets([[.2,0,0]]*a.num_envs);env.reset();policy.reset()
  initial=[{k:v.clone() for k,v in actor.state_dict().items()} for actor in (policy.walk,policy.recovery)]
  samples=[]
  with torch.no_grad():
   for step in range(round(a.seconds/raw.step_dt)):
    _,_,done,_=env.step(policy(env.get_observations()))
    assert not done.any() and torch.all(raw.episode_length_buf==step+1)
    physics_health(raw)
    if (step+1)%5==0:
     r=raw.scene['robot'].data;m=measurements(raw,policy)
     values=np.column_stack((r.root_link_pos_w[:,:2].cpu().numpy(),r.heading_w.cpu().numpy(),m[:,[0,1,2,3,4]],policy.switch.mode.cpu().numpy()))
     samples.append(values)
    if (step+1)%round(30/raw.step_dt)==0:print(f'PROGRESS {(step+1)*raw.step_dt:.0f}s / {a.seconds:.0f}s',flush=True)
  data=np.asarray(samples);times=np.arange(1,len(data)+1)*raw.step_dt*5
  headings=np.unwrap(data[:,:,2],axis=0);start=int(np.searchsorted(times,5.));rows=[]
  for i in range(a.num_envs):
   xy=data[start:,i,:2];heading=headings[start:,i];delta=xy-xy[0]
   angle=heading[0];lateral=-np.sin(angle)*delta[:,0]+np.cos(angle)*delta[:,1]
   forward=np.cos(angle)*delta[:,0]+np.sin(angle)*delta[:,1]
   rows.append(dict(env=i,duration_after_settle_s=float(times[-1]-times[start]),heading_change_deg=float(np.rad2deg(heading[-1]-heading[0])),heading_span_deg=float(np.rad2deg(np.ptp(heading))),mean_heading_rate_rad_s=float((heading[-1]-heading[0])/(times[-1]-times[start])),final_lateral_m=float(lateral[-1]),max_abs_lateral_m=float(np.abs(lateral).max()),forward_displacement_m=float(forward[-1]),path_length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),mean_body_vx=float(data[start:,i,5].mean()),mean_body_wz=float(data[start:,i,7].mean()),recovery_entries=sum(t['env']==i and t['to']=='RECOVER' for t in policy.transitions),final_mode=int(data[-1,i,8])))
  for actor,before in zip((policy.walk,policy.recovery),initial):assert all(torch.equal(v,actor.state_dict()[k]) for k,v in before.items())
  np.savez_compressed(a.output/'trajectory.npz',times=times,states=data,heading_unwrapped=headings,columns=['x','y','heading_wrapped','height','tilt','vx_body','vy_body','wz_body','mode'])
  with (a.output/'trajectory.csv').open('w') as f:
   w=csv.writer(f);w.writerow(['seconds','env','x_m','y_m','heading_deg','height_m','tilt_deg','vx_body','vy_body','wz_body','mode'])
   for j,time in enumerate(times):
    for i in range(a.num_envs):w.writerow([time,i,*data[j,i,:2],np.rad2deg(headings[j,i]),*data[j,i,3:]])
  write_json(a.output/'complete.json',dict(results=rows,weights_and_normalizers_unchanged=True,training=False))
  print('COMPLETE',json.dumps(rows),flush=True)
 finally:env.close()
if __name__=='__main__':main()
