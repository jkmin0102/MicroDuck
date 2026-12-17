"""Paired snapshot replays, no-push regressions, and command diagnostics. No training."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import shutil
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from play_walk_recovery import ROOT, TASK, make_cfg, load_actor
from evaluate_recovery_robustness import VectorPolicy, TaskWindow, measurements, write_json, BASELINE
from recovery_snapshot import capture, combine, restore, physics_health, sha256
from recovery_switch import RecoverySwitch, SwitchConfig
from recovery_switch_candidate import PersistentTiltSwitch, PersistentTiltConfig
from recovery_switch_low_pose import LowPoseSwitch, LowPoseConfig

DEFAULT_SOURCE = ROOT / 'logs/train_20261106_023905/test'


def seed(value):
    np.random.seed(value); torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def rollout(env, policy, seconds, commands):
    raw = env.unwrapped
    policy.set_targets(commands)
    win = TaskWindow(raw.num_envs, raw.step_dt)
    ever = np.zeros(raw.num_envs, bool)
    entered = np.zeros(raw.num_envs, int)
    first_soft = np.full(raw.num_envs, np.nan)
    first_low = np.full(raw.num_envs, np.nan)
    mean_history = []
    for step in range(round(seconds / raw.step_dt)):
        old = policy.switch.mode.cpu().numpy().copy()
        _, _, done, _ = env.step(policy(env.get_observations()))
        assert not done.any() and torch.all(raw.episode_length_buf == step+1)
        physics_health(raw)
        state = measurements(raw, policy)
        modes = policy.switch.mode.cpu().numpy()
        entered += (old != RecoverySwitch.RECOVER) & (modes == RecoverySwitch.RECOVER)
        if isinstance(policy.switch, PersistentTiltSwitch):
            hit = policy.switch.last_persistent_enter.cpu().numpy() & np.isnan(first_soft)
            first_soft[hit] = (step+1)*raw.step_dt
        if isinstance(policy.switch, LowPoseSwitch):
            hit = policy.switch.last_low_pose_enter.cpu().numpy() & np.isnan(first_low)
            first_low[hit] = (step+1)*raw.step_dt
        final, mean = win.update(state, modes, commands)
        ever |= final
        mean_history.append(state[:,[2,4]])
    tail = np.mean(mean_history[-round(min(10.,seconds)/raw.step_dt):],axis=0)
    return [dict(ever_task=bool(ever[i]), final_task=bool(final[i]), recovery_entries=int(entered[i]),
        low_pose_entries=int(policy.switch.low_pose_entries[i]) if isinstance(policy.switch,LowPoseSwitch) else 0,
        persistent_entries=int(policy.switch.persistent_entries[i]) if isinstance(policy.switch,PersistentTiltSwitch) else 0,
        first_persistent_s=None if np.isnan(first_soft[i]) else float(first_soft[i]),
        first_low_pose_s=None if np.isnan(first_low[i]) else float(first_low[i]),
        final_upright_hold_s=float(win.hold[i]),
        final_mode=RecoverySwitch.NAMES[int(modes[i])], final_height_m=float(state[i,0]),final_tilt_deg=float(state[i,1]),
        last3_vx=float(mean[i,0]), last3_wz=float(mean[i,1]), last10_vx=float(tail[i,0]), last10_wz=float(tail[i,1]))
        for i in range(raw.num_envs)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--suite',choices=('snapshots','controls','recover'),default='snapshots')
    p.add_argument('--num-envs',type=int,default=32)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--seed',type=int,default=20261106)
    p.add_argument('--include-case',nargs='*',default=[],help='Additional cases for the 60-second recovery diagnosis')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if not 1<=args.num_envs<=256 or args.repeats<1:p.error('Invalid environment count or repeats')
    args.output=args.output or ROOT/'logs/low_pose_probe'/f"{datetime.now(ZoneInfo('Asia/Seoul')):%Y%m%d_%H%M%S_%f}_{args.suite}"
    args.output.mkdir(parents=True,exist_ok=False)
    baseline=json.loads((args.source/'manifest.json').read_text())['baseline']
    for name,digest in baseline['compatibility_files'].items():
        assert sha256(ROOT/name)==digest, f'Baseline environment changed: {name}'
    paths={k:ROOT/v['path'] for k,v in baseline['checkpoints'].items()}
    for k,path in paths.items():assert sha256(path)==baseline['checkpoints'][k]['sha256']
    source=json.loads((args.source/'index.json').read_text())
    source_manifest=json.loads((args.source/'manifest.json').read_text())
    assert source_manifest['baseline']['checkpoints']==baseline['checkpoints']
    if args.suite=='snapshots':
        cases=[r for r in source['trials'] if r['snapshot']]
        variants=['previous','low_pose']
        seconds=20.
    elif args.suite=='controls':
        cases=[r for r in source['trials'] if not r['pushes']]
        variants=['previous','low_pose']
        seconds=45.
    else:
        cases=[r for r in source['trials'] if 'recovery_stalled' in r['failure_reasons'] or r['id'] in args.include_case]
        assert set(args.include_case)<=set(r['id'] for r in cases)
        variants=['low_pose']
        seconds=60.
    files=[Path(__file__),Path(__file__).with_name('recovery_switch_candidate.py'),Path(__file__).with_name('recovery_switch_low_pose.py'),Path(__file__).with_name('evaluate_recovery_robustness.py'),Path(__file__).with_name('recovery_snapshot.py')]
    (args.output/'source').mkdir()
    for f in files:shutil.copy2(f,args.output/'source'/f.name)
    manifest=dict(suite=args.suite,source=str(args.source),source_index_sha256=sha256(args.source/'index.json'),
        cases=[r['id'] for r in cases], variants=variants, num_envs=args.num_envs, repeats=args.repeats,
        seconds=seconds, seed=args.seed, baseline=baseline, persistent=asdict(PersistentTiltConfig()),low_pose=asdict(LowPoseConfig()),training=False,
        scripts={f.name:sha256(f) for f in files},
        notes='Paired initial state and RNG seeds; future noise is resampled, trajectories are not bit-exact. Old snapshots start the new low-pose timer at zero. Controls use fresh startup worlds restored between variants. Recover suite allows 60 seconds without further pushes.')
    write_json(args.output/'manifest.json',manifest)
    print('OUTPUT',args.output,flush=True)
    configure_torch_backends()
    env=None; results=[]
    try:
        raw=ManagerBasedRlEnv(cfg=make_cfg(args.num_envs,args.seed),device='cuda:0')
        env=RslRlVecEnvWrapper(raw,clip_actions=load_rl_cfg(TASK).clip_actions)
        policy=VectorPolicy(raw,load_actor(env,paths['walk']),load_actor(env,paths['recovery']),.2,args.output,SwitchConfig())
        policy.set_targets([[.2,0,0]]*args.num_envs)
        env.reset();policy.reset()
        startup=capture(raw,policy,range(raw.num_envs))
        states=[{k:v.clone() for k,v in a.state_dict().items()} for a in (policy.walk,policy.recovery)]
        with torch.no_grad():
            for offset in range(0,len(cases),args.num_envs):
                chunk=cases[offset:offset+args.num_envs]
                padded=chunk+[chunk[-1]]*(args.num_envs-len(chunk))
                snapshot=None if args.suite=='controls' else combine([torch.load(args.source/r['snapshot'],weights_only=True,map_location='cpu')['snapshot'] for r in padded])
                for repeat in range(args.repeats):
                    for variant in variants:
                        seed(args.seed+offset*10+repeat)
                        policy.switch=(LowPoseSwitch if variant=='low_pose' else PersistentTiltSwitch)(raw.num_envs,raw.device,raw.step_dt,SwitchConfig())
                        env.reset(); restore(raw,policy,startup if snapshot is None else snapshot)
                        commands=[list(r['command']) for r in padded]
                        if variant in ('half_yaw','zero_yaw'):
                            for c in commands:c[2]*=.5 if variant=='half_yaw' else 0.
                        data=rollout(env,policy,seconds,commands)
                        for i,row in enumerate(data[:len(chunk)]):
                            row.update(id=chunk[i]['id'],variant=variant,repeat=repeat,
                                original_command=chunk[i]['command'],tested_command=commands[i],
                                source_failure_reasons=chunk[i]['failure_reasons'])
                        results.extend(data[:len(chunk)])
                        write_json(args.output/'results.json',results)
                        print(f"{args.suite} chunk={offset//args.num_envs+1} repeat={repeat} {variant}: final {sum(r['final_task'] for r in data[:len(chunk)])}/{len(chunk)}, persistent entries {sum(r['persistent_entries'] for r in data[:len(chunk)])}",flush=True)
        for actor,state in zip((policy.walk,policy.recovery),states):
            assert all(torch.equal(v,actor.state_dict()[k]) for k,v in state.items())
        summary={}
        for variant in variants:
            rr=[r for r in results if r['variant']==variant]
            summary[variant]=dict(trials=len(rr),ever_task=sum(r['ever_task'] for r in rr),final_task=sum(r['final_task'] for r in rr),
                persistent_entries=sum(r['persistent_entries'] for r in rr),low_pose_entries=sum(r['low_pose_entries'] for r in rr),recovery_entries=sum(r['recovery_entries'] for r in rr),
                final_modes=dict(Counter(r['final_mode'] for r in rr)))
        write_json(args.output/'complete.json',dict(summary=summary,weights_and_normalizers_unchanged=True,training=False))
        print('COMPLETE',json.dumps(summary),flush=True)
    except BaseException as exc:
        write_json(args.output/'incomplete.json',dict(error=repr(exc)))
        raise
    finally:
        if env is not None:env.close()


if __name__=='__main__':main()
