"""Scenario coverage and task-dependent success criteria, without a simulator."""
import sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from robustness_cases import make_cases, task_motion_ok


def test_balanced_coverage_and_seed():
    cases = make_cases()
    assert len(cases) == 1824
    assert len({c['id'] for c in cases}) == len(cases)
    assert cases == make_cases()
    assert cases != make_cases(seed=77)
    assert set(Counter(c['command_name'] for c in cases).values()) == {304}
    assert sum(not c['pushes'] for c in cases) == 96
    assert sum(len(c['pushes']) == 2 for c in cases) == 864
    assert set(c['pushes'][0]['direction_body_deg'] for c in cases if c['pushes']) == set(range(0,360,45))
    cells = Counter((c['command_name'], c['band'], c['timing'], c['pushes'][0]['direction_body_deg'], len(c['pushes']))
                    for c in cases if c['pushes'])
    assert set(cells.values()) == {2}
    for c in cases:
        if c['pushes']:
            assert 2 <= c['pushes'][0]['time_s'] <= 10
            assert all(.5 <= p['delta_v_m_s'] <= 1.6 for p in c['pushes'])
        if len(c['pushes']) == 2:
            assert 12 <= c['pushes'][1]['time_s']-c['pushes'][0]['time_s'] <= 14
            assert c['pushes'][1]['time_s'] <= 24


def test_stationary_is_not_walking_and_turn_sign_matters():
    assert task_motion_ok([0,0,0], 0,0,0,0)
    assert not task_motion_ok([.2,0,0], 0,0,0,0)
    assert task_motion_ok([.2,0,0], .1,0,.1,0)
    assert not task_motion_ok([0,0,-.6], 0,.4,0,.4)
    assert task_motion_ok([0,0,-.6], 0,-.4,0,.4)
    assert not task_motion_ok([.2,0,.6], .1,0,.1,0)
    assert not task_motion_ok([0,0,0], .2,0,.2,0)
    assert not task_motion_ok([0,0,0], 0,.6,0,.6)
