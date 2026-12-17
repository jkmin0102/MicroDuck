"""One final fresh-seed full test of the selected walker with fixed recovery."""
import argparse,json,sys
from pathlib import Path
from recovery_snapshot import sha256
from evaluate_recovery_robustness_v2 import main as evaluate
ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True);p.add_argument('--plan-only',action='store_true');a=p.parse_args()
 manifest=json.loads((ROOT/'baselines/walk_recovery_v1/manifest.json').read_text())
 # Verify unchanged baseline dependencies. mdp.py is the copied baseline plus
 # appended experiment functions; existing evaluation uses the original factories.
 base=ROOT/'data/baseline_mdp.py'
 assert sha256(base)==manifest['compatibility_files']['src/mjlab_microduck/tasks/mdp.py']
 assert (ROOT/'src/mjlab_microduck/tasks/mdp.py').read_bytes().startswith(base.read_bytes())
 for name,digest in manifest['compatibility_files'].items():
  if name!='src/mjlab_microduck/tasks/mdp.py':assert sha256(ROOT/name)==digest,name
 manifest['compatibility_files']['src/mjlab_microduck/tasks/mdp.py']=sha256(ROOT/'src/mjlab_microduck/tasks/mdp.py')
 manifest['checkpoints']['walk']={'path':str(a.checkpoint.resolve()),'sha256':sha256(a.checkpoint)}
 manifest['experiment_note']='Selected walking fine-tune, original frozen recovery, opt-in persistent-tilt switch. No shared baseline promotion.'
 manifest_path=a.output.with_name(a.output.name+'_baseline.json')
 assert not manifest_path.exists();manifest_path.write_text(json.dumps(manifest,indent=2))
 sys.argv=[sys.argv[0],'--baseline',str(manifest_path),'--output',str(a.output),'--seed','20261108','--num-envs','32','--repeats','2']+(['--plan-only'] if a.plan_only else [])
 evaluate()
if __name__=='__main__':main()
