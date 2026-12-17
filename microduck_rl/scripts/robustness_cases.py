"""Deterministic, balanced recovery stress-test cases and explicit task metrics."""
import math
import numpy as np

COMMANDS = {
    'stand': (0., 0., 0.), 'forward': (.2, 0., 0.),
    'turn_left': (0., 0., .6), 'turn_right': (0., 0., -.6),
    'forward_left': (.2, 0., .6), 'forward_right': (.2, 0., -.6),
}
BANDS = {'mild': (.5, .8), 'medium': (.8, 1.2), 'strong': (1.2, 1.6)}
TIMES = {'early': (2., 4.), 'middle': (4., 7.), 'late': (7., 10.)}


def make_cases(seed=20261105, repeats=2):
    if repeats < 1:
        raise ValueError('repeats must be positive')
    rng = np.random.default_rng(seed)
    cases = []
    for repeat in range(repeats):
        for name, command in COMMANDS.items():
            for direction in range(8):
                for band, (lo, hi) in BANDS.items():
                    for timing, (tlo, thi) in TIMES.items():
                        for count in (1, 2):
                            first = float(rng.uniform(tlo, thi))
                            times = [first] if count == 1 else [first, first + float(rng.uniform(12., 14.))]
                            pushes = [dict(time_s=t, direction_body_deg=float((direction * 45 + k * 135) % 360),
                                           delta_v_m_s=float(rng.uniform(lo, hi))) for k, t in enumerate(times)]
                            cases.append(dict(command_name=name, command=list(command), band=band,
                                              timing=timing, pushes=pushes, repeat=repeat))
                cases.append(dict(command_name=name, command=list(command), band='control',
                                  timing='none', pushes=[], repeat=repeat))
    rng.shuffle(cases)
    for i, case in enumerate(cases):
        case['id'] = f'case_{i:05d}'
    return cases


def task_motion_ok(command, mean_vx, mean_wz, mean_planar_speed, mean_ang_speed):
    """Minimum task resumption, NOT precise velocity tracking accuracy.

    Height/tilt/mode must independently stay valid for the full 3 s window.
    Translation and rotation each need the requested direction when nonzero.
    """
    vx, _, wz = command
    if vx and math.copysign(1., vx) * mean_vx < .05:
        return False
    if wz and math.copysign(1., wz) * mean_wz < .15:
        return False
    if not vx and not wz:
        return mean_planar_speed <= .08 and mean_ang_speed <= .4
    return True
