"""A reset or a transient upright pose must not masquerade as a completed roll."""
import importlib.util
from pathlib import Path
import sys
import torch

spec = importlib.util.spec_from_file_location("roulade_ground_pick_switch", Path(__file__).parents[1] / "scripts/roulade_ground_pick_switch.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Switch = module.RouladeGroundPickSwitch


def tick(s, count=1, progress=360., head=True, height=.116, tilt=0., speed=0., feet=True, joint_speed=0., lin_speed=0.):
    for _ in range(count):
        result = s.update(*(torch.full((len(s.mode),), v) for v in
                          (progress, head, height, tilt, speed, feet, joint_speed, lin_speed)))
    return result


def test_initial_standing_and_partial_roll_do_not_start_pick():
    s = Switch(1, "cpu", .02)
    tick(s, count=100, progress=0., head=False)
    tick(s, count=100, progress=200.)
    tick(s, count=100, head=False)
    assert s.mode.item() == s.ROLL


def test_continuous_supported_standing_required_after_roll():
    s = Switch(1, "cpu", .02)
    tick(s, count=24)
    tick(s, feet=False)
    tick(s, count=24)
    assert s.mode.item() == s.ROLL
    tick(s, speed=2.)
    tick(s, count=24)
    phase, enter = tick(s)
    assert not enter.item() and s.mode.item() == s.SETTLE
    tick(s, count=49)
    phase, enter = tick(s)
    assert enter.item() and phase.item() == 0. and s.mode.item() == s.PICK


def test_full_four_seconds_then_hold_without_restart():
    s = Switch(1, "cpu", .02)
    tick(s, count=75)
    tick(s, count=140)  # historical runtime cut-off must not apply here
    assert s.mode.item() == s.PICK
    phase, _ = tick(s, count=59)
    assert s.mode.item() == s.PICK and abs(phase.item() - .995) < 1e-6
    phase, _ = tick(s)
    assert s.mode.item() == s.HOLD
    phase, _ = tick(s, count=500)
    assert s.mode.item() == s.HOLD and abs(phase.item() - .9) < 1e-6
    s.reset()
    assert s.mode.item() == s.ROLL and s.pick_steps.item() == 0


def test_worlds_switch_independently():
    s = Switch(2, "cpu", .02)
    for _ in range(25):
        s.update(torch.tensor([360., 0.]), torch.tensor([True, False]),
                 torch.full((2,), .116), torch.zeros(2), torch.zeros(2), torch.ones(2, dtype=torch.bool))
    assert s.mode.tolist() == [s.SETTLE, s.ROLL]


def test_walk_requires_own_settle_full_duration_and_measured_stop():
    s = Switch(1, "cpu", .02, module.SequenceConfig(walk_duration_s=3.))
    tick(s, count=25)
    assert s.mode.item() == s.WALK_READY
    tick(s, count=50, joint_speed=.6)
    assert s.mode.item() == s.WALK_READY
    tick(s, count=25)
    assert s.mode.item() == s.WALK and s.walk_steps.item() == 0
    tick(s, count=149, lin_speed=.2, feet=False)
    assert s.mode.item() == s.WALK
    tick(s, lin_speed=.2)
    assert s.mode.item() == s.STOP
    tick(s, count=100, lin_speed=.06)
    assert s.mode.item() == s.STOP
    tick(s, count=24)
    tick(s, feet=False)
    tick(s, count=24)
    assert s.mode.item() == s.STOP
    phase, enter = tick(s)
    assert s.mode.item() == s.SETTLE and not enter.item()
    assert abs(phase.item() - .9) < 1e-6
    tick(s, count=49)
    assert s.mode.item() == s.SETTLE
    phase, enter = tick(s)
    assert s.mode.item() == s.PICK and enter.item() and phase.item() == 0.
    tick(s, count=200)
    assert s.mode.item() == s.HOLD
    s.reset()
    assert s.mode.item() == s.ROLL and s.walk_steps.item() == 0


def test_walking_worlds_stop_independently():
    s = Switch(2, "cpu", .02, module.SequenceConfig(walk_duration_s=3.))
    tick(s, count=200)
    assert s.mode.tolist() == [s.STOP, s.STOP]
    for _ in range(25):
        s.update(torch.full((2,), 360.), torch.ones(2, dtype=torch.bool),
                 torch.full((2,), .116), torch.zeros(2), torch.zeros(2),
                 torch.ones(2, dtype=torch.bool), torch.zeros(2), torch.tensor([0., .2]))
    assert s.mode.tolist() == [s.SETTLE, s.STOP]
