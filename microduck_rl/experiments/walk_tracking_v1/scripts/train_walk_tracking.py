"""Warm-start only the walker; retain the frozen recovery policy and select on held-out scenarios."""
import argparse,json,os,subprocess,sys,shutil
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from recovery_snapshot import sha256,physics_health
from recovery_schedule import scheduled_runner
ROOT=Path(__file__).resolve().parents[1];TASK='Mjlab-WalkTracking-Flat-MicroDuck'

class RetentionStop(RuntimeError):
 pass

def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def selection(result,baseline):
 # A one-trial tolerance allows rollout variability, but fails closed on broad retention loss.
 reasons=[]
 for name in ('stand','forward','turn_left','turn_right'):
  if result['retention'][name]['passed'] < baseline['retention'][name]['passed']-1:reasons.append(name)
 if result['control_pass']<baseline['control_pass']-1:reasons.append('controls')
 if result['final_task_ok']<baseline['final_task_ok']-1:reasons.append('connection')
 accuracy=result['forward_mae']+.2*result['yaw_mae']
 return not reasons,accuracy,reasons

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--updates',type=int,default=4000);p.add_argument('--num-envs',type=int,default=2048)
 p.add_argument('--seed',type=int,default=42);p.add_argument('--eval-every',type=int,default=500)
 p.add_argument('--smoke',action='store_true');a=p.parse_args()
 if min(a.updates,a.num_envs,a.eval_every)<1:p.error('Counts must be positive')
 if a.smoke and (a.updates>5 or a.num_envs>64):p.error('Smoke limited to 5 updates / 64 envs')
 from mjlab_microduck.tasks import mdp
 assert Path(mdp.__file__).is_relative_to(ROOT),'Wrong source package; use the isolated launcher'
 a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
 source=ROOT/'baselines/walk_recovery_v1/walk.pt';recovery=ROOT/'baselines/walk_recovery_v1/recovery.pt'
 before={str(f):sha256(f) for f in (source,recovery,ROOT/'data/walk_starts.pt')}
 baseline_manifest=json.loads((ROOT/'baselines/walk_recovery_v1/manifest.json').read_text())
 for name,path in (('walk',source),('recovery',recovery)):
  assert sha256(path)==baseline_manifest['checkpoints'][name]['sha256']
 assert sha256(ROOT/'data/walk_starts.pt')==json.loads((ROOT/'data/dataset.json').read_text())['sha256']
 # A frozen source manifest makes results auditable when teammates work concurrently.
 files=list((ROOT/'src').rglob('*.py'))+[Path(__file__),ROOT/'scripts/evaluate_walk_tracking.py',ROOT/'scripts/evaluate_recovery_robustness.py',ROOT/'scripts/recovery_switch_candidate.py']
 write(a.output/'experiment.json',dict(task=TASK,updates=a.updates,num_envs=a.num_envs,seed=a.seed,smoke=a.smoke,
  source_checkpoints=before,source_files={str(f.relative_to(ROOT)):sha256(f) for f in files},
  optimizer='fresh Adam, fixed learning rate 1e-4; actor/critic/normalizers loaded',
  bank='25% kinematic starts, 75% regular starts; fresh DR/history, not exact replay',validation_seed=20261107,test_seed=20261108))
 cfg=load_env_cfg(TASK);agent=load_rl_cfg(TASK);cfg.seed=agent.seed=a.seed;cfg.scene.num_envs=a.num_envs
 agent.logger='tensorboard';agent.upload_model=False;agent.save_interval=1;agent.max_iterations=a.updates
 dump_yaml(a.output/'params/env.yaml',asdict(cfg));dump_yaml(a.output/'params/agent.yaml',asdict(agent))
 baseline=None;best=None;best_path=str(source);bad_count=0
 def evaluate(checkpoint,completed):
  nonlocal baseline,best,best_path,bad_count
  folder=a.output/'evaluations'/f'update_{completed:05d}';folder.parent.mkdir(exist_ok=True)
  cmd=[sys.executable,'-u',str(ROOT/'scripts/evaluate_walk_tracking.py'),'--checkpoint',str(checkpoint),'--output',str(folder)]
  with folder.with_suffix('.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,MICRODUCK_WARM_START='0'))
  result=json.loads((folder/'results.json').read_text())
  if baseline is None:baseline=result
  eligible,score,reasons=selection(result,baseline)
  if best is None or (eligible and score<best):best=score;best_path=str(Path(checkpoint).resolve())
  bad_count=0 if eligible else bad_count+1
  record=dict(update=completed,checkpoint=str(checkpoint),eligible=eligible,accuracy_error=score,retention_failures=reasons,
    final_task_ok=result['final_task_ok'],trials=result['trials'],best_checkpoint=best_path)
  with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  write(a.output/'best_checkpoint.json',dict(checkpoint=best_path,accuracy_error=best,selection='Eligible retention gates, then forward MAE + .2*yaw MAE',baseline_can_win=True))
  print('EVALUATED',json.dumps(record),flush=True)
  if bad_count>=2:
   write(a.output/'stopped.json',record);raise RetentionStop('Two retention failures; stopping with the best checkpoint preserved')
 configure_torch_backends()
 runner_cls=scheduled_runner(load_runner_cls(TASK),start_update=0,updates=a.updates,save_every=250,
     eval_every=0 if a.smoke else a.eval_every,evaluate=evaluate)
 env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg,device='cuda:0'),clip_actions=agent.clip_actions)
 try:
  runner=runner_cls(env,asdict(agent),str(a.output),device='cuda:0')
  os.environ['MICRODUCK_WARM_START']='1'
  runner.load(str(source),load_cfg={'actor':True,'critic':True,'optimizer':False,'iteration':False},strict=True,map_location='cuda:0')
  os.environ['MICRODUCK_WARM_START']='0'
  assert runner.current_learning_iteration==env.unwrapped.common_step_counter==0
  assert len(runner.alg.optimizer.state)==0
  env.reset();obs=env.get_observations();assert obs['actor'].shape[-1]==61
  assert runner.alg.actor(obs).shape==(a.num_envs,14)
  if not a.smoke:evaluate(source,0)
  stopped=False
  try:runner.learn(num_learning_iterations=a.updates,init_at_random_ep_len=True)
  except RetentionStop:stopped=True
  completed=int(runner.current_learning_iteration)+1
  assert completed<=a.updates and env.unwrapped.common_step_counter==completed*agent.num_steps_per_env
  physics_health(env.unwrapped)
  for model in (runner.alg.actor,runner.alg.critic):assert all(torch.isfinite(v).all() for v in model.state_dict().values())
  final=a.output/f'model_{runner.current_learning_iteration}.pt';assert final.is_file()
 finally:env.close()
 for f,digest in before.items():assert sha256(Path(f))==digest
 if a.smoke:best_path=str(final)
 shutil.copy2(best_path,a.output/'selected_walk.pt')
 from mjlab_microduck.export import run_export,ExportConfig
 result=run_export(TASK,ExportConfig(checkpoint_file=str(a.output/'selected_walk.pt'),num_envs=1,device='cuda:0',onnx_file=str(a.output/'walk.onnx')))
 import onnxruntime as ort
 session=ort.InferenceSession(str(result.onnx_path),providers=['CPUExecutionProvider'])
 inp=session.get_inputs()[0];assert inp.shape==[1,61]
 action=session.run(None,{inp.name:np.zeros((1,61),np.float32)})[0];assert action.shape==(1,14) and np.isfinite(action).all()
 if not a.smoke:
  with (a.output/'test.log').open('w') as log:
   subprocess.run([sys.executable,'-u',str(ROOT/'scripts/evaluate_walk_full.py'),'--checkpoint',str(a.output/'selected_walk.pt'),'--output',str(a.output/'test')],stdout=log,stderr=subprocess.STDOUT,check=True)
 write(a.output/'complete.json',dict(updates=completed,requested_updates=a.updates,stopped_for_retention=stopped,smoke=a.smoke,final_checkpoint=str(final),selected_checkpoint=str(a.output/'selected_walk.pt'),selected_from=best_path,onnx=str(result.onnx_path),recovery_unchanged=True,source_unchanged=True))
 print('COMPLETE',a.output,flush=True)
if __name__=='__main__':main()
