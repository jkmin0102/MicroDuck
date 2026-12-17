import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from recovery_switch_candidate import PersistentTiltSwitch
from recovery_switch_low_pose import LowPoseSwitch

def update(s,h=.093,t=33.,a=0.,count=1):
    for _ in range(count):out=s.update(torch.tensor([h]),torch.tensor([t]),torch.tensor([a]))
    return out

def test_stalled_low_pose_enters_after_one_second():
    old=PersistentTiltSwitch(1,'cpu',.02);new=LowPoseSwitch(1,'cpu',.02)
    update(old,count=100);assert old.mode.item()==old.WALK
    update(new,count=49);assert new.mode.item()==new.WALK
    f,enter,_=update(new);assert new.mode.item()==new.RECOVER and enter.item() and f.item()==0.
    assert new.low_pose_entries.item()==1
    new.reset();assert new.low_pose_time.item()==new.low_pose_entries.item()==0

def test_height_tilt_motion_and_duration_all_required():
    s=LowPoseSwitch(1,'cpu',.02)
    for h,t,a in ((.11,33.,0.),(.09,10.,0.),(.09,33.,.6)):
        update(s,h,t,a,count=100);assert s.mode.item()==s.WALK
    update(s,count=49);update(s,h=.11);update(s,count=49)
    assert s.mode.item()==s.WALK

def test_existing_hard_gate_and_ramp_unchanged():
    a=PersistentTiltSwitch(1,'cpu',.02);b=LowPoseSwitch(1,'cpu',.02)
    for h,t,speed,count in ((.116,5.,.2,100),(.06,60.,2.,5),(.116,0.,0.,50),(.093,33.,0.,50)):
        for _ in range(count):
            x=update(a,h,t,speed);y=update(b,h,t,speed)
            assert all(torch.equal(v,w) for v,w in zip(x,y))
            assert torch.equal(a.mode,b.mode)
    assert b.low_pose_entries.item()==0
