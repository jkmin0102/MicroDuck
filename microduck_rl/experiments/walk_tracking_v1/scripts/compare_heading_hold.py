"""Paired physical initial states, frozen actors: body-forward vs ideal-sensor heading hold."""
import argparse,json,math,shutil
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from evaluate_recovery_robustness import ROOT,TASK,make_cfg,load_actor,measurements,write_json,TaskWindow
from heading_hold import HeadingHoldPolicy,HeadingHoldConfig
from recovery_switch import SwitchConfig,RecoverySwitch
from recovery_switch_low_pose import capture_low_pose
from recovery_snapshot import restore,combine,sha256,physics_health
SOURCE=ROOT/'logs/train_20261106_023905/test'

def build(n,seed,paths,output):
 raw=ManagerBasedRlEnv(cfg=make_cfg(n,seed),device='cuda:0')
 env=RslRlVecEnvWrapper(raw,clip_actions=load_rl_cfg(TASK).clip_actions)
 policy=HeadingHoldPolicy(raw,load_actor(env,paths['walk']),load_actor(env,paths['recovery']),.2,output,SwitchConfig())
 policy.set_targets([[.2,0,0]]*n);env.reset();policy.reset()
 return env,policy

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',choices=('viewer','matrix'),default='viewer')
 p.add_argument('--seed',type=int);p.add_argument('--seconds',type=float,default=180.)
 p.add_argument('--pairs',type=int,default=16);p.add_argument('--smoke',action='store_true');p.add_argument('--output',type=Path)
 a=p.parse_args();a.seed=a.seed if a.seed is not None else (42 if a.suite=='viewer' else 20261109)
 pairs=1 if a.suite=='viewer' else a.pairs
 if pairs<1 or a.seconds<120:p.error('Positive pairs and >=120 seconds required; smoke overrides duration')
 seconds=12. if a.smoke else a.seconds
 a.output=a.output or ROOT/'logs/heading_hold'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_{a.suite}'
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'source').mkdir();(a.output/'failures').mkdir()
 baseline=json.loads((SOURCE/'manifest.json').read_text())['baseline']
 for name,h in baseline['compatibility_files'].items():assert sha256(ROOT/name)==h,name
 paths={k:ROOT/v['path'] for k,v in baseline['checkpoints'].items()}
 for k,path in paths.items():assert sha256(path)==baseline['checkpoints'][k]['sha256']
 files=[Path(__file__),Path(__file__).with_name('heading_hold.py'),Path(__file__).with_name('recovery_switch_low_pose.py'),Path(__file__).with_name('evaluate_recovery_robustness.py')]
 for f in files:shutil.copy2(f,a.output/'source'/f.name)
 cases=[]
 for i in range(pairs):
  push=(a.suite=='matrix' and i>=pairs//2) or a.smoke
  events=([{'time_s':4.,'angle_deg':0.,'delta_v':1.1}] if a.smoke else [{'time_s':40.,'angle_deg':(i*45)%360,'delta_v':1.1},{'time_s':100.,'angle_deg':(i*45+135)%360,'delta_v':1.3}]) if push else []
  cases.append(dict(pair=i,command=[.2,0,0],pushes=events))
 write_json(a.output/'manifest.json',dict(suite=a.suite,seed=a.seed,pairs=pairs,seconds=seconds,smoke=a.smoke,baseline=baseline,controller=asdict(HeadingHoldConfig()),cases=cases,training=False,heading_sensor='simulator ground-truth heading_w, not an IMU estimator',pairing='Exactly duplicated physical/BAM/observation initial states; separate future noise; no bit-exact trajectory claim.',scripts={f.name:sha256(f) for f in files}))
 configure_torch_backends();single=None
 # Reproduce the one-robot startup distribution before expanding it into a pair.
 if a.suite=='viewer':
  e,pol=build(1,a.seed,paths,a.output)
  try:single=capture_low_pose(e.unwrapped,pol,[0])
  finally:e.close()
 env,policy=build(2*pairs,a.seed,paths,a.output);raw=env.unwrapped
 try:
  snaps=[single] if single is not None else [capture_low_pose(raw,policy,[i]) for i in range(pairs)]
  initial=combine(snaps+snaps);restore(raw,policy,initial);policy.set_targets([[.2,0,0]]*(2*pairs))
  policy.heading.enabled[:pairs]=False;policy.heading.enabled[pairs:]=True
  torch.save(initial,a.output/'initial_physical_state.pt')
  robot=raw.scene['robot'].data
  xy0=robot.root_link_pos_w[:,:2].cpu().numpy().copy();yaw0=robot.heading_w.cpu().numpy().copy()
  weights=[{k:v.clone() for k,v in actor.state_dict().items()} for actor in (policy.walk,policy.recovery)]
  window=TaskWindow(2*pairs,raw.step_dt);ever_after_push=np.zeros(2*pairs,bool);last_push=np.full(2*pairs,-1)
  events=[];samples=[];times=[];commands=[[.2,0,0]]*(2*pairs)
  schedule={}
  for c in cases:
   for event in c['pushes']:schedule.setdefault(round(event['time_s']/raw.step_dt),[]).append((c['pair'],event))
  with torch.no_grad():
   for step in range(round(seconds/raw.step_dt)):
    for i,event in schedule.get(step,[]):
     for j in (i,i+pairs):
      angle=float(robot.heading_w[j])+math.radians(event['angle_deg']);dx=event['delta_v']*math.cos(angle);dy=event['delta_v']*math.sin(angle)
      push_by_setting_velocity(raw,torch.tensor([j],device=raw.device),{'x':(dx,dx),'y':(dy,dy)})
      events.append(dict(env=j,**event,mode_before=RecoverySwitch.NAMES[int(policy.switch.mode[j])],world_delta=[dx,dy]));last_push[j]=step;ever_after_push[j]=False
    if step in schedule:raw.sim.forward()
    _,_,done,_=env.step(policy(env.get_observations()))
    assert not done.any() and torch.all(raw.episode_length_buf==step+1)
    physics_health(raw);state=measurements(raw,policy);modes=policy.switch.mode.cpu().numpy()
    task,mean=window.update(state,modes,commands)
    ever_after_push|=task&(last_push>=0)&((step+1-last_push)*raw.step_dt>=3.)
    if (step+1)%5==0:
     samples.append(np.column_stack((robot.root_link_pos_w[:,:2].cpu().numpy(),robot.heading_w.cpu().numpy(),state[:,[0,1,2,3,4]],modes,policy.heading.last_correction.cpu().numpy())))
     times.append((step+1)*raw.step_dt)
    if (step+1)%round(30/raw.step_dt)==0:print('PROGRESS',a.suite,(step+1)*raw.step_dt,'/',seconds,flush=True)
  data=np.asarray(samples);times=np.asarray(times);unwrapped=np.unwrap(data[:,:,2],axis=0);start=np.searchsorted(times,5.);results=[]
  for j in range(2*pairs):
   delta=data[start:,j,:2]-xy0[j];side=-np.sin(yaw0[j])*delta[:,0]+np.cos(yaw0[j])*delta[:,1]
   along=np.cos(yaw0[j])*delta[:,0]+np.sin(yaw0[j])*delta[:,1]
   err=np.arctan2(np.sin(data[:,j,2]-yaw0[j]),np.cos(data[:,j,2]-yaw0[j]))
   tail=times>=seconds-3.;good=(data[:,j,8]==0)&(data[:,j,3]>=.10)&(data[:,j,4]<=20)
   row=dict(pair=j%pairs,variant='heading_hold' if j>=pairs else 'baseline',pushes=bool(cases[j%pairs]['pushes']),
    final_task=bool(task[j]),final_heading_ok_10deg=bool(np.all(good[tail]) and np.max(np.abs(err[tail]))<=math.radians(10)),
    final_heading_error_deg=float(np.rad2deg(err[-1])),last3_max_abs_heading_error_deg=float(np.rad2deg(np.max(np.abs(err[tail])))),
    accumulated_heading_change_deg=float(np.rad2deg(unwrapped[-1,j]-unwrapped[start,j])),
    final_lateral_m=float(side[-1]),max_abs_lateral_m=float(np.abs(side).max()),forward_displacement_m=float(along[-1]),
    mean_body_vx=float(data[start:,j,5].mean()),last3_body_vx=float(mean[j,0]),recovery_entries=sum(t['env']==j and t['to']=='RECOVER' for t in policy.transitions),
    resumed_after_last_push=bool(ever_after_push[j]),final_mode=RecoverySwitch.NAMES[int(modes[j])],final_height=float(state[j,0]),final_tilt=float(state[j,1]))
   results.append(row)
   if not row['final_task'] or not row['final_heading_ok_10deg']:
    # Preserve outer-controller state explicitly; generic recovery snapshots alone cannot replay it.
    record=dict(snapshot=capture_low_pose(raw,policy,[j]),heading_state={k:getattr(policy.heading,k)[j:j+1].cpu().clone() for k in ('reference','integral','active','enabled')},metadata=row)
    torch.save(record,a.output/'failures'/f'{row["variant"]}_{row["pair"]:03d}.pt')
  for actor,w in zip((policy.walk,policy.recovery),weights):assert all(torch.equal(v,actor.state_dict()[k]) for k,v in w.items())
  np.savez_compressed(a.output/'trajectory.npz',times=times,states=data,heading_unwrapped=unwrapped,initial_xy=xy0,initial_heading=yaw0,columns=['x','y','heading','height','tilt','vx','vy','wz','mode','correction'])
  write_json(a.output/'results.json',results);write_json(a.output/'events.json',events);write_json(a.output/'transitions.json',policy.transitions)
  summary={}
  for variant in ('baseline','heading_hold'):
   for pushed in (False,True):
    rr=[r for r in results if r['variant']==variant and r['pushes']==pushed]
    if rr:summary[f'{variant}/{"push" if pushed else "control"}']=dict(trials=len(rr),final_task=sum(r['final_task'] for r in rr),heading_ok=sum(r['final_heading_ok_10deg'] for r in rr),max_lateral_m=max(r['max_abs_lateral_m'] for r in rr),median_last_heading_error_deg=float(np.median([abs(r['final_heading_error_deg']) for r in rr])),recovery_entries=sum(r['recovery_entries'] for r in rr))
  write_json(a.output/'complete.json',dict(summary=summary,weights_and_normalizers_unchanged=True,training=False));print('COMPLETE',json.dumps(summary),flush=True)
 finally:env.close()
if __name__=='__main__':main()
