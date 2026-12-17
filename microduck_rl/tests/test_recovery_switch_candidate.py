import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from recovery_switch_candidate import PersistentTiltSwitch
from recovery_switch import RecoverySwitch


def update(s, tilt=40., ang=0., height=.108, count=1):
    for _ in range(count):
        out=s.update(torch.full((s.mode.numel(),),height),torch.full((s.mode.numel(),),tilt),torch.full((s.mode.numel(),),ang))
    return out


def test_persistent_tilt_debounce_and_command_gate():
    s=PersistentTiltSwitch(1,'cpu',.02)
    update(s,count=49)
    assert s.mode.item()==s.WALK
    frac,enter,_=update(s)
    assert enter.item() and frac.item()==0 and s.mode.item()==s.RECOVER
    assert s.persistent_entries.item()==1
    update(s,tilt=0.,height=.116,count=50)
    assert s.mode.item()==s.RAMP
    update(s,tilt=40.,count=50)  # soft detection must not interrupt RAMP
    assert s.mode.item()==s.WALK and s.persistent_entries.item()==1
    s.reset()
    assert s.persistent_time.item()==0 and s.persistent_entries.item()==0


def test_normal_motion_and_brief_tilt_do_not_trigger():
    s=PersistentTiltSwitch(1,'cpu',.02)
    update(s,tilt=10.,count=100)
    update(s,tilt=40.,count=30)
    update(s,tilt=40.,ang=.6,count=1)  # reset continuity
    update(s,tilt=40.,count=30)
    update(s,tilt=30.,count=100)
    assert s.mode.item()==s.WALK
    assert s.persistent_entries.item()==0


def test_hard_fall_gate_remains_fast_and_batch_independent():
    s=PersistentTiltSwitch(2,'cpu',.02)
    for _ in range(5):
        s.update(torch.tensor([.06,.108]),torch.tensor([60.,40.]),torch.zeros(2))
    assert s.mode.tolist()==[s.RECOVER,s.WALK]
    assert s.persistent_entries.tolist()==[0,0]
    for _ in range(45):
        s.update(torch.tensor([.06,.108]),torch.tensor([60.,40.]),torch.zeros(2))
    assert s.mode.tolist()==[s.RECOVER,s.RECOVER]
    assert s.persistent_entries.tolist()==[0,1]


def test_dormant_detector_matches_baseline_through_full_recovery_cycle():
    baseline=RecoverySwitch(3,'cpu',.02)
    candidate=PersistentTiltSwitch(3,'cpu',.02)
    segments=[(40.,.2,.108,49), (10.,.7,.116,10),
              (60.,1.,.06,10), (0.,0.,.116,110), (40.,.6,.108,100)]
    for tilt,ang,height,count in segments:
        for _ in range(count):
            inputs=(torch.full((3,),height),torch.full((3,),tilt),torch.full((3,),ang))
            actual=candidate.update(*inputs)
            expected=baseline.update(*inputs)
            assert all(torch.equal(a,b) for a,b in zip(actual,expected))
            for name in ('mode','fall_time','stand_time','ramp_time'):
                assert torch.equal(getattr(candidate,name),getattr(baseline,name))
    assert candidate.persistent_entries.sum().item()==0
