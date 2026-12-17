"""Fixed fresh-seed selection battery: controls + frozen-recovery connection tests."""
import argparse,json,hashlib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
import evaluate_recovery_robustness as ev
from evaluate_recovery_robustness_v2 import CandidatePolicy
from recovery_switch_candidate import capture_with_persistent_timer
from recovery_switch import SwitchConfig
from robustness_cases import make_cases
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=20261107)
 p.add_argument('--smoke',action='store_true');a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False);(a.output/'failures').mkdir()
 cases=[];pool=make_cases(a.seed,1)
 for name in ('stand','forward','turn_left','turn_right','forward_left','forward_right'):
  rows=[c for c in pool if c['command_name']==name]
  cases += [c for c in rows if not c['pushes']][:6]
  for direction in (0,45,90,135,180,225):
   cases.append(next(c for c in rows if len(c['pushes'])==2 and c['pushes'][0]['direction_body_deg']==direction and c['band']=='medium'))
 if a.smoke:cases=cases[:1]+[next(c for c in cases if c['command_name']=='forward' and c['pushes'])]
 ev.write_json(a.output/'plan.json',cases)
 ev.write_json(a.output/'manifest.json',dict(seed=a.seed,checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=ev.sha256(a.checkpoint),recovery_sha256=ev.sha256(ROOT/'baselines/walk_recovery_v1/recovery.pt'),training=False,smoke=a.smoke))
 configure_torch_backends();n=8 if a.smoke else 32
 raw=ManagerBasedRlEnv(cfg=ev.make_cfg(n,a.seed),device='cuda:0')
 env=RslRlVecEnvWrapper(raw,clip_actions=load_rl_cfg(ev.TASK).clip_actions)
 try:
  policy=CandidatePolicy(raw,ev.load_actor(env,a.checkpoint),ev.load_actor(env,ROOT/'baselines/walk_recovery_v1/recovery.pt'),.2,a.output,SwitchConfig())
  policy.set_targets([[.2,0,0]]*n);ev.capture=capture_with_persistent_timer
  rows=[];replays=[];args=SimpleNamespace(output=a.output,seconds=45.,failure_after=8.,replay_seconds=12.)
  with torch.no_grad():
   for batch,offset in enumerate(range(0,len(cases),n)):
    result=ev.run_batch(env,policy,cases[offset:offset+n],args,batch);rows+=result['trials'];replays+=result['replays']
    ev.write_json(a.output/'index.json',dict(trials=rows,replays=replays))
  summary=ev.summarize(rows,replays)
  controls=[r for r in rows if not r['pushes']]
  moving=[r for r in controls if r['command'][0]>0]
  turns=[r for r in controls if r['command'][2]!=0]
  # Accuracy is measured against the requested velocity, not just the minimum success threshold.
  summary.update(control_pass=sum(r['final_task_ok_3s'] for r in controls),control_trials=len(controls),
    forward_mae=float(np.mean([abs(r['final_mean_vx']-r['command'][0]) for r in moving])) if moving else None,
    yaw_mae=float(np.mean([abs(r['final_mean_wz']-r['command'][2]) for r in turns])) if turns else None,
    retention={name:dict(passed=sum(r['final_task_ok_3s'] for r in rows if r['command_name']==name),trials=sum(r['command_name']==name for r in rows)) for name in ('stand','forward','turn_left','turn_right','forward_left','forward_right')})
  ev.write_json(a.output/'results.json',summary);print('COMPLETE',a.output,summary['final_task_ok'],len(rows),flush=True)
 finally:env.close()
if __name__=='__main__':main()
