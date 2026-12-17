"""Pose changes require measured poses, not just elapsed time or old roll progress."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from full_sequence_switch import FullSequenceSwitch
from roulade_ground_pick_switch import SequenceConfig


def tick(s, n=1, height=.116, tilt=0., knees=0., feet=True):
    values = (360., True, height, tilt, 0., feet, 0., 0., knees)
    for _ in range(n):
        s.update(*(torch.full(s.mode.shape, value) for value in values))


def test_supine_recovery_and_full_sit_rise_are_required():
    s = FullSequenceSwitch(1, "cpu", .02, SequenceConfig(walk_duration_s=3.))
    tick(s, 200, height=.06, tilt=90.)
    assert s.mode.item() == s.RECOVER
    tick(s, 25)
    assert s.mode.item() == s.SIT_READY
    tick(s, 25)
    assert s.mode.item() == s.SIT
    tick(s, 150)  # Remaining upright is not a completed sit.
    assert s.mode.item() == s.SIT
    tick(s, 100, height=.06, knees=.2)
    assert s.mode.item() == s.SIT
    tick(s, 24, height=.06, knees=1.3)
    assert s.mode.item() == s.SIT
    tick(s, height=.06, knees=1.3)
    assert s.mode.item() == s.RISE
    tick(s, 120, height=.06, knees=1.3)
    assert s.mode.item() == s.RISE
    tick(s, 25)
    assert s.mode.item() == s.ROLL and s.roll_started.item()
    s.reset()
    assert s.mode.item() == s.RECOVER and not s.roll_started.item()


def test_trained_two_second_posture_ramps_are_not_cut_short():
    s = FullSequenceSwitch(1, "cpu", .02, SequenceConfig(stand_hold_s=.25, walk_duration_s=3.))
    s.mode.fill_(s.SIT)
    tick(s, 100, height=.06, knees=1.3)
    assert s.mode.item() == s.SIT
    tick(s, height=.06, knees=1.3)
    assert s.mode.item() == s.RISE
    tick(s, 100)
    assert s.mode.item() == s.RISE
    tick(s)
    assert s.mode.item() == s.ROLL


def test_prefix_worlds_advance_independently():
    s = FullSequenceSwitch(2, "cpu", .02, SequenceConfig(walk_duration_s=3.))
    for _ in range(25):
        s.update(torch.zeros(2), torch.zeros(2, dtype=torch.bool),
                 torch.tensor([.116, .06]), torch.tensor([0., 90.]), torch.zeros(2),
                 torch.ones(2, dtype=torch.bool), torch.zeros(2), torch.zeros(2), torch.zeros(2))
    assert s.mode.tolist() == [s.SIT_READY, s.RECOVER]
