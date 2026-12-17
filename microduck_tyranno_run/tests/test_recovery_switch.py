"""Policy transitions must resist chatter and require a stable recovery."""
import importlib.util
from pathlib import Path
import sys
import torch

spec = importlib.util.spec_from_file_location("recovery_switch", Path(__file__).parents[1] / "scripts/recovery_switch.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
RecoverySwitch = module.RecoverySwitch


def tick(s, z=.116, tilt=0., omega=0., count=1):
    for _ in range(count):
        result = s.update(*(torch.tensor([v]) for v in (z, tilt, omega)))
    return result


def test_fall_debounce_and_stable_hold():
    s = RecoverySwitch(1, "cpu", .02)
    tick(s, tilt=80, count=4)
    assert s.mode.item() == s.WALK
    tick(s)
    tick(s, z=.06, count=5)
    assert s.mode.item() == s.RECOVER
    tick(s, count=49)
    assert s.mode.item() == s.RECOVER
    tick(s, omega=3.)  # unstable: must restart the entire hold
    tick(s, count=49)
    assert s.mode.item() == s.RECOVER
    fraction, _, leave = tick(s)
    assert s.mode.item() == s.RAMP and leave.item() and fraction.item() == 0.
    fraction, _, _ = tick(s, count=25)
    assert .49 < fraction.item() < .51
    tick(s, count=25)
    assert s.mode.item() == s.WALK


def test_fall_during_ramp_reenters_recovery_and_reset_clears_state():
    s = RecoverySwitch(1, "cpu", .02)
    tick(s, tilt=90, count=5)
    tick(s, count=50)
    assert s.mode.item() == s.RAMP
    tick(s, tilt=90, count=5)
    assert s.mode.item() == s.RECOVER and s.ramp_time.item() == 0.
    s.reset()
    assert s.mode.item() == s.WALK and s.fall_time.item() == 0.


def test_batch_modes_are_independent():
    s = RecoverySwitch(2, "cpu", .02)
    for _ in range(5):
        fraction, _, _ = s.update(torch.tensor([.06, .116]), torch.tensor([90., 0.]), torch.zeros(2))
    assert s.mode.tolist() == [s.RECOVER, s.WALK]
    assert fraction.tolist() == [0., 1.]
