"""Prepare upright kinematic starts from diagnosed trials; not motion imitation."""
from pathlib import Path
import json, hashlib
import torch
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parents[1]/'logs/recovery_robustness/20261106_003723_913186'
rows=json.loads((SOURCE/'index.json').read_text())['trials']
q=[];v=[];ids=[];layout=None
for row in rows:
    if not row['snapshot']:continue
    p=SOURCE/row['snapshot'];m=json.loads(p.with_suffix('.json').read_text())
    if m['mode']!='WALK' or m['height_m']<.1 or m['tilt_deg']>20:continue
    s=torch.load(p,weights_only=True,map_location='cpu')['snapshot']
    if layout is not None:assert layout==s['layout']
    layout=s['layout'];q.append(s['state']['data']['qpos']);v.append(s['state']['data']['qvel']);ids.append(row['id'])
assert len(q)>0
bank={'schema':1,'layout':layout,'split':'train','qpos':torch.cat(q),'qvel':torch.cat(v),'case_ids':ids,
      'contract':'Kinematics only; fresh DR and controller history. Previously diagnosed trials are training data; validation uses new scenarios.'}
path=ROOT/'data/walk_starts.pt';assert not path.exists();torch.save(bank,path)
(ROOT/'data/dataset.json').write_text(json.dumps({'source':str(SOURCE),'case_ids':ids,'states':len(q),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'validation_seed':20261107,'test_seed':20261108},indent=2))
print('Prepared upright starts:',len(q))
