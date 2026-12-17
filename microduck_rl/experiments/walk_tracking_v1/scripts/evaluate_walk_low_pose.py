"""Evaluate selected walk + frozen recovery with the opt-in low-pose switch."""
import argparse,json,sys,shutil
from dataclasses import asdict
from pathlib import Path
from datetime import datetime
import evaluate_recovery_robustness as ev
from recovery_switch_low_pose import LowPoseSwitch,LowPoseConfig,capture_low_pose
from recovery_switch_candidate import PersistentTiltConfig
ROOT=Path(__file__).resolve().parents[1]

class LowPosePolicy(ev.VectorPolicy):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.switch=LowPoseSwitch(self.raw.num_envs,self.raw.device,self.raw.step_dt,self.switch.cfg)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);p.add_argument('--seed',type=int,default=20261108)
 p.add_argument('--num-envs',type=int,default=32);p.add_argument('--smoke',action='store_true');p.add_argument('--plan-only',action='store_true')
 a=p.parse_args();a.output=a.output or ROOT/'logs/low_pose_full'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
 write=ev.write_json
 def write_manifest(path,value):
  if path.name=='manifest.json':
   value['candidate_switch']=asdict(PersistentTiltConfig());value['low_pose_switch']=asdict(LowPoseConfig())
   value['candidate_note']='Same selected walker and frozen recovery; low height + tilt + low angular speed must persist for 1s in WALK. Older snapshot timers start at zero.'
   for f in (Path(__file__),Path(__file__).with_name('recovery_switch_candidate.py'),Path(__file__).with_name('recovery_switch_low_pose.py')):
    value['scripts'][f.name]=ev.sha256(f);shutil.copy2(f,path.parent/'source'/f.name)
  write(path,value)
 ev.VectorPolicy=LowPosePolicy;ev.capture=capture_low_pose;ev.write_json=write_manifest
 sys.argv=[sys.argv[0],'--baseline',str(ROOT/'logs/train_20261106_023905/test_baseline.json'),'--output',str(a.output),'--seed',str(a.seed),'--num-envs',str(a.num_envs),'--repeats','2']
 if a.smoke:sys.argv+=['--smoke','--failure-after','.1']
 if a.plan_only:sys.argv+=['--plan-only']
 ev.main()
if __name__=='__main__':main()
