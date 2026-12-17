"""Frozen-policy robustness evaluation; no training, video or in-trial resets.

Uses body-relative horizontal delta-velocity kicks, fixed physics timesteps,
pre-push baselines, controls, repeated kicks and saved/restarted failures.
"""
import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import shutil
from pathlib import Path
import time

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.events import push_by_setting_velocity
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.utils.torch import configure_torch_backends

from play_walk_recovery import ROOT, TASK, make_cfg, load_actor, ConnectedPolicy
from recovery_snapshot import capture, combine, restore, physics_health, sha256
from recovery_switch import RecoverySwitch, SwitchConfig
from robustness_cases import make_cases, task_motion_ok

BASELINE = ROOT / 'baselines/walk_recovery_v1/manifest.json'


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


class VectorPolicy(ConnectedPolicy):
    """Same switch/actors as baseline, with vector twist commands per world."""
    def set_targets(self, commands):
        self.targets = torch.tensor(commands, dtype=torch.float32, device=self.raw.device)
        assert self.targets.shape == (self.raw.num_envs, 3)

    def __call__(self, obs):
        if not torch.isfinite(self.raw.sim.data.qpos).all() or not torch.isfinite(self.raw.sim.data.qvel).all():
            raise RuntimeError('Non-finite state')
        before = self.switch.mode.clone()
        fraction, _, _ = self.switch.update(*self.state())
        twist = fraction[:, None] * self.targets
        self.command = twist[:, 0]  # schema-1 snapshots keep this scalar field
        inputs = obs.clone()
        assert inputs['actor'].shape == (self.raw.num_envs, 61)
        inputs['actor'][:, 48:] = 0.
        inputs['actor'][:, 48:51] = twist
        for name in ('twist', 'head_pose', 'body_pose'):
            self.raw.command_manager.get_command(name).zero_()
        self.raw.command_manager.get_command('twist')[:] = twist
        walk_action = self.walk(inputs)
        inputs['actor'][:, 48:] = 0.
        recovery_action = self.recovery(inputs)
        action = torch.where((self.switch.mode == RecoverySwitch.RECOVER)[:, None], recovery_action, walk_action)
        if not torch.isfinite(action).all():
            raise RuntimeError('Non-finite policy action')
        for i in (before != self.switch.mode).nonzero().flatten().tolist():
            self.transitions.append({'step': self.step, 'env': i,
                'from': RecoverySwitch.NAMES[int(before[i])], 'to': RecoverySwitch.NAMES[int(self.switch.mode[i])]})
        self.previous_action = action.clone()
        self.step += 1
        return action


def measurements(raw, policy):
    h, tilt, ang = policy.state()
    robot = raw.scene['robot'].data
    vel = robot.root_link_lin_vel_b
    return torch.stack((h, tilt, vel[:, 0], vel[:, 1], robot.root_link_ang_vel_b[:, 2],
                        ang, torch.linalg.vector_norm(vel[:, :2], dim=1)), dim=1).cpu().numpy()


class TaskWindow:
    def __init__(self, n, dt):
        self.dt = dt
        self.length = round(3. / dt)
        self.values = deque(maxlen=self.length)
        self.hold = np.zeros(n)

    def update(self, state, modes, commands):
        self.values.append(state[:, [2, 4, 6, 5]].copy())
        good = (modes == RecoverySwitch.WALK) & (state[:, 0] >= .10) & (state[:, 1] <= 20.)
        self.hold = np.where(good, self.hold + self.dt, 0.)
        mean = np.mean(self.values, axis=0)
        result = np.array([task_motion_ok(c, *v) for c, v in zip(commands, mean)])
        return result & (self.hold >= 3. - 1e-5) & (len(self.values) == self.length), mean


def replay_candidates(env, policy, candidates, seconds):
    if not candidates:
        return []
    raw = env.unwrapped
    original = capture(raw, policy, range(raw.num_envs))
    original_targets = policy.targets.clone()
    padded = candidates + [candidates[-1]] * (raw.num_envs - len(candidates))
    commands = [c['metadata']['command'] for c in padded]
    try:
        env.reset()
        restore(raw, policy, combine([c['snapshot'] for c in padded]))
        policy.set_targets(commands)
        window = TaskWindow(raw.num_envs, raw.step_dt)
        ever = np.zeros(raw.num_envs, dtype=bool)
        with torch.no_grad():
            for step in range(round(seconds / raw.step_dt)):
                _, _, done, _ = env.step(policy(env.get_observations()))
                assert not done.any() and torch.all(raw.episode_length_buf == step + 1)
                physics_health(raw)
                state = measurements(raw, policy)
                modes = policy.switch.mode.cpu().numpy()
                final, _ = window.update(state, modes, commands)
                ever |= final
        return [dict(id=c['metadata']['id'], initial_state_verified=True,
                     ever_task_resumed=bool(ever[i]), final_task_resumed=bool(final[i]),
                     reproduced_task_failure=not bool(ever[i]), final_height_m=float(state[i, 0]),
                     final_tilt_deg=float(state[i, 1]), final_mode=RecoverySwitch.NAMES[int(modes[i])])
                for i, c in enumerate(candidates)]
    finally:
        env.reset()
        restore(raw, policy, original)
        policy.targets = original_targets
        restored = capture(raw, policy, range(raw.num_envs))
        assert torch.equal(original['state']['imu'], restored['state']['imu'])
        for name, fields in original['state']['actuators'].items():
            for field, tensor in fields.items():
                assert torch.equal(tensor, restored['state']['actuators'][name][field])


def run_batch(env, policy, cases, args, batch):
    raw, n = env.unwrapped, env.num_envs
    dt = raw.step_dt
    padded = cases + [cases[-1]] * (n - len(cases))
    commands = [c['command'] for c in padded]
    env.reset(); policy.reset(); policy.transitions.clear(); policy.set_targets(commands)
    window = TaskWindow(n, dt)
    recovery_age = np.zeros(n); undetected_age = np.zeros(n)
    entries = {}; saved = {}; rows = []
    last_leave = np.full(n, -1); last_push = np.full(n, -1)
    schedule = defaultdict(list)
    for i, case in enumerate(padded):
        rows.append({**case, 'events': [], 'entered_recovery': 0, 'pre_first_push_recovery': False,
                     'failure_reasons': [], 'snapshot': None})
        for event in case['pushes']:
            schedule[round(event['time_s'] / dt)].append((i, event))
    final = np.zeros(n, dtype=bool); mean = np.zeros((n, 4))
    trajectory = []
    max_contacts = max_constraints = 0
    wall = time.perf_counter()

    def save_failure(i, reason, step, state):
        if i >= len(cases):
            return
        if reason not in rows[i]['failure_reasons']:
            rows[i]['failure_reasons'].append(reason)
        if i in saved:
            return
        cid = cases[i]['id']
        snapshot = capture(raw, policy, [i])
        meta = dict(id=cid, category=reason, time_s=(step + 1) * dt, command=commands[i],
                    scenario=cases[i], height_m=float(state[i, 0]), tilt_deg=float(state[i, 1]),
                    mode=RecoverySwitch.NAMES[int(policy.switch.mode[i])],
                    replay_contract='Same initial physical/controller state; fresh future noise. No further kicks in replay.')
        payload = dict(snapshot=snapshot, entry_snapshot=entries.get(i, snapshot), metadata=meta)
        path = args.output / 'failures' / f'{cid}.pt'
        torch.save(payload, path)
        write_json(path.with_suffix('.json'), meta)
        rows[i]['snapshot'] = str(path.relative_to(args.output))
        saved[i] = payload

    for step in range(round(args.seconds / dt)):
        # Directions are relative to each robot's yaw at the actual kick time.
        for i, event in schedule.get(step, []):
            q = raw.scene['robot'].data.root_link_quat_w[i].cpu().numpy()
            w, x, y, z = q
            yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            angle = yaw + np.deg2rad(event['direction_body_deg'])
            dx, dy = float(event['delta_v_m_s'] * np.cos(angle)), float(event['delta_v_m_s'] * np.sin(angle))
            rows[i]['events'].append({**event, 'applied_time_s': step * dt,
                'world_delta_v': [dx, dy], 'mode_before': RecoverySwitch.NAMES[int(policy.switch.mode[i])],
                'pre_push_task_ok_3s': bool(final[i]), 'pre_push_mean_vx': float(mean[i, 0]),
                'pre_push_mean_wz': float(mean[i, 1]), 'entered_recovery': False,
                'task_resumed_3s': False, 'time_to_task_s': None})
            last_push[i] = step
            push_by_setting_velocity(raw, torch.tensor([i], device=raw.device), {'x': (dx, dx), 'y': (dy, dy)})
        if step in schedule:
            raw.sim.forward()
        before = policy.switch.mode.cpu().numpy().copy()
        _, _, done, _ = env.step(policy(env.get_observations()))
        assert not done.any() and torch.all(raw.episode_length_buf == step + 1), 'Unexpected reset'
        nc, ne = physics_health(raw)
        max_contacts, max_constraints = max(max_contacts, nc), max(max_constraints, ne)
        state = measurements(raw, policy)
        modes = policy.switch.mode.cpu().numpy()
        recovering = modes == RecoverySwitch.RECOVER
        recovery_age = np.where(recovering, recovery_age + dt, 0.)
        off_pose = (state[:, 0] < .10) | (state[:, 1] > 20.)
        undetected_age = np.where((modes == RecoverySwitch.WALK) & off_pose, undetected_age + dt, 0.)
        for i in np.flatnonzero((before != RecoverySwitch.RECOVER) & recovering):
            rows[i]['entered_recovery'] += 1
            if last_push[i] < 0:
                rows[i]['pre_first_push_recovery'] = True
            if i < len(cases):
                entries[i] = capture(raw, policy, [int(i)])
            # A new external kick invalidates attribution to the handoff.
            if last_leave[i] >= 0 and step - last_leave[i] <= round(4. / dt) and last_push[i] <= last_leave[i]:
                save_failure(i, 'handoff_instability', step, state)
        for i in np.flatnonzero((before == RecoverySwitch.RECOVER) & (modes == RecoverySwitch.RAMP)):
            last_leave[i] = step
        final, mean = window.update(state, modes, commands)
        for i, row in enumerate(rows):
            if row['events']:
                event = row['events'][-1]
                event['entered_recovery'] |= bool(recovering[i])
                # The full successful window must follow this kick.
                if final[i] and (step + 1 - last_push[i]) * dt >= 3. - 1e-5:
                    event['task_resumed_3s'] = True
                    if event['time_to_task_s'] is None:
                        event['time_to_task_s'] = (step + 1 - last_push[i]) * dt
        for i in np.flatnonzero((recovery_age >= args.failure_after - 1e-5) & off_pose):
            save_failure(i, 'recovery_stalled', step, state)
        for i in np.flatnonzero(undetected_age >= 2. - 1e-5):
            save_failure(i, 'walk_unstable_without_recovery', step, state)
        if step % 10 == 0:
            trajectory.append(np.column_stack((state[:len(cases)], modes[:len(cases)])))
    for i, row in enumerate(rows[:len(cases)]):
        if not final[i]:
            reason = ('control_failure' if not row['pushes'] else
                      'recovery_unfinished' if modes[i] == RecoverySwitch.RECOVER else
                      'command_not_resumed' if not off_pose[i] else 'unstable_at_end')
            save_failure(i, reason, step, state)
        row.update(final_task_ok_3s=bool(final[i]), final_mode=RecoverySwitch.NAMES[int(modes[i])],
                   final_height_m=float(state[i, 0]), final_tilt_deg=float(state[i, 1]),
                   final_mean_vx=float(mean[i, 0]), final_mean_wz=float(mean[i, 1]))
    transitions = [t for t in policy.transitions if t['env'] < len(cases)]
    candidates = list(saved.values())
    replays = replay_candidates(env, policy, candidates, args.replay_seconds)
    result = dict(trials=rows[:len(cases)], replays=replays, transitions=transitions,
                  padded_worlds=n-len(cases), max_contacts=max_contacts, max_constraints=max_constraints,
                  wall_seconds=time.perf_counter()-wall)
    np.savez_compressed(args.output / f'batch_{batch:03d}_trajectory.npz', states=np.asarray(trajectory),
        columns=['height_m', 'tilt_deg', 'vx_body', 'vy_body', 'wz_body', 'ang_speed', 'planar_speed', 'mode'], sample_dt=dt*10)
    write_json(args.output / f'batch_{batch:03d}.json', result)
    return result


def summarize(rows, replays):
    groups = defaultdict(list)
    for row in rows:
        key = f"{row['command_name']}/{row['band']}/{'repeat' if len(row['pushes']) == 2 else 'single' if row['pushes'] else 'control'}"
        groups[key].append(row)
    counts = lambda values: dict(trials=len(values), final_task_ok=sum(r['final_task_ok_3s'] for r in values),
        entered_recovery=sum(r['entered_recovery'] > 0 for r in values),
        failures_saved=sum(r['snapshot'] is not None for r in values))
    directions, timings = defaultdict(list), defaultdict(list)
    events = [event for row in rows for event in row['events']]
    for row in rows:
        if row['pushes']:
            directions[str(int(row['pushes'][0]['direction_body_deg']))].append(row)
            timings[row['timing']].append(row)
    recovery_events = [e for e in events if e['entered_recovery']]
    latencies = [e['time_to_task_s'] for e in recovery_events if e['task_resumed_3s']]
    return {**counts(rows), 'groups': {k: counts(v) for k, v in sorted(groups.items())},
            'by_first_direction_deg': {k: counts(v) for k, v in sorted(directions.items())},
            'by_timing': {k: counts(v) for k, v in sorted(timings.items())},
            'push_events': len(events),
            'push_events_pre_task_ok_3s': sum(e['pre_push_task_ok_3s'] for e in events),
            'push_events_with_recovery': len(recovery_events),
            'push_events_recovered_and_resumed': sum(e['task_resumed_3s'] for e in recovery_events),
            'kick_to_3s_task_window_s_p50_p95': np.percentile(latencies, [50,95]).tolist() if latencies else None,
            'failure_reasons': dict(Counter(reason for row in rows for reason in row['failure_reasons'])),
            'replays': len(replays), 'reproduced_task_failures': sum(r['reproduced_task_failure'] for r in replays)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--num-envs', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--seed', type=int, default=20261105)
    parser.add_argument('--seconds', type=float, default=45.)
    parser.add_argument('--failure-after', type=float, default=8.)
    parser.add_argument('--replay-seconds', type=float, default=12.)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='12 representative scenarios only; not a benchmark')
    parser.add_argument('--plan-only', action='store_true', help='Write exact scenario plan without GPU execution')
    args = parser.parse_args()
    if not 1 <= args.num_envs <= 256 or args.repeats < 1 or args.seconds < 40 or args.failure_after <= 0 or args.replay_seconds < 4:
        parser.error('Require num-envs 1..256, repeats >=1, seconds >=40, failure-after >0, replay-seconds >=4')
    args.output = args.output or ROOT / 'logs/recovery_robustness' / datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    args.output.mkdir(parents=True, exist_ok=False)
    baseline = json.loads(args.baseline.read_text())
    checkpoints = {k: ROOT / v['path'] for k, v in baseline['checkpoints'].items()}
    for k, path in checkpoints.items():
        assert sha256(path) == baseline['checkpoints'][k]['sha256'], f'Changed baseline: {k}'
    for name, digest in baseline['compatibility_files'].items():
        assert sha256(ROOT / name) == digest, f'Baseline environment changed: {name}; use the archived baseline in an isolated copy or review a new baseline version.'
    assert asdict(SwitchConfig()) == baseline['switch'], 'Baseline switch changed'
    cases = make_cases(args.seed, args.repeats)
    if args.smoke:
        cases = [next(c for c in cases if c['command_name'] == name and len(c['pushes']) == count)
                 for name in ('stand','forward','turn_left','turn_right','forward_left','forward_right') for count in (0,2)]
    write_json(args.output / 'plan.json', cases)
    manifest = dict(baseline=baseline, training=False, video=False, smoke=args.smoke, seed=args.seed,
        num_envs=args.num_envs, trials=len(cases), seconds=args.seconds, failure_after=args.failure_after,
        replay_seconds=args.replay_seconds, switch=asdict(SwitchConfig()),
        kicks='Add horizontal velocity in robot-yaw frame at scheduled time; not a force in Newtons.',
        repeats='Second kick is scheduled 12..14 s after first, even if still recovering; mode_before recorded.',
        success='WALK + height>=.10 + tilt<=20 for 3s, vx direction >=.05 for translation, wz direction >=.15 for turns; stationary planar<=.08 and ang speed<=.4.',
        interpretation='Early kicks may precede 3s baseline window. Control failures and pre-push failures must not be attributed to recovery. Similar poses and reused randomized worlds are not independent experiments.',
        scripts={p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name('robustness_cases.py'),
                 Path(__file__).with_name('play_walk_recovery.py'), Path(__file__).with_name('recovery_switch.py'),
                 Path(__file__).with_name('recovery_snapshot.py'))})
    manifest['plan_sha256'] = sha256(args.output / 'plan.json')
    source_dir = args.output / 'source'
    source_dir.mkdir()
    for name in manifest['scripts']:
        shutil.copy2(Path(__file__).with_name(name), source_dir / name)
    write_json(args.output / 'manifest.json', manifest)
    print(f'PLAN {len(cases)} trials, {(len(cases)+args.num_envs-1)//args.num_envs} batches: {args.output}', flush=True)
    if args.plan_only:
        return
    configure_torch_backends()
    env = None
    try:
        raw = ManagerBasedRlEnv(cfg=make_cfg(args.num_envs, args.seed), device='cuda:0')
        env = RslRlVecEnvWrapper(raw, clip_actions=load_rl_cfg(TASK).clip_actions)
        policy = VectorPolicy(raw, load_actor(env, checkpoints['walk']), load_actor(env, checkpoints['recovery']),
                              .2, args.output, SwitchConfig())
        policy.set_targets([[.2, 0, 0]] * args.num_envs)
        before = [{k: v.clone() for k, v in a.state_dict().items()} for a in (policy.walk, policy.recovery)]
        (args.output / 'failures').mkdir()
        rows, replays = [], []
        with torch.no_grad():
            for batch, offset in enumerate(range(0, len(cases), args.num_envs)):
                result = run_batch(env, policy, cases[offset:offset+args.num_envs], args, batch)
                rows.extend(result['trials']); replays.extend(result['replays'])
                write_json(args.output / 'index.json', dict(trials=rows, replays=replays, batches_complete=batch+1))
                write_json(args.output / 'summary.json', summarize(rows, replays))
                print(f"BATCH {batch+1}: {sum(r['final_task_ok_3s'] for r in result['trials'])}/{len(result['trials'])} task OK, {len(result['replays'])} restarts, {result['wall_seconds']:.1f}s wall", flush=True)
        for actor, state in zip((policy.walk, policy.recovery), before):
            assert all(torch.equal(value, actor.state_dict()[k]) for k, value in state.items()), 'Policy changed'
        for k, path in checkpoints.items():
            assert sha256(path) == baseline['checkpoints'][k]['sha256']
        write_json(args.output / 'complete.json', {**summarize(rows, replays), 'training': False,
                   'smoke': args.smoke, 'weights_and_normalizers_unchanged': True})
        print('COMPLETE', args.output, flush=True)
    except BaseException as exc:
        write_json(args.output / 'incomplete.json', dict(error=repr(exc), note='Only batches admitted to index.json count; other files are provisional.'))
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
