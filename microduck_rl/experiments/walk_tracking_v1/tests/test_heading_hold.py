import sys,math
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from heading_hold import HeadingHold
from recovery_switch import RecoverySwitch as S

def test_correct_sign_wrap_limits_and_no_accumulation_into_requested_command():
    h=HeadingHold(1,'cpu',.02);c=torch.tensor([[.2,0.,0.]]);walk=torch.tensor([S.WALK])
    h.update(torch.tensor([math.pi-.01]),c,walk)
    out=h.update(torch.tensor([-math.pi+.01]),c,walk)
    assert -.04<out[0,2]<0 and c[0,2]==0
    for _ in range(1000):out=h.update(torch.tensor([0.]),c,walk)
    assert abs(out[0,2])<=.400001 and abs(h.integral[0])<=.150001

def test_turn_stop_and_disabled_worlds_pass_through_and_reacquire():
    h=HeadingHold(3,'cpu',.02);h.enabled[2]=False;mode=torch.zeros(3,dtype=torch.long)
    c=torch.tensor([[.2,0.,0.]]*3);h.update(torch.zeros(3),c,mode)
    out=h.update(torch.ones(3),c,mode);assert out[2,2]==0 and out[0,2]<0
    changed=torch.tensor([[.2,0.,.6],[0.,0.,0.],[.2,0.,0.]])
    assert torch.equal(h.update(torch.ones(3),changed,mode),changed)
    out=h.update(torch.ones(3)*2,c,mode);assert out[0,2]==0 and out[1,2]==0

def test_recovery_preserves_goal_but_freezes_correction_and_integral():
    h=HeadingHold(1,'cpu',.02);c=torch.tensor([[.2,0.,0.]])
    h.update(torch.tensor([.5]),c,torch.tensor([S.WALK]))
    h.update(torch.tensor([.6]),c,torch.tensor([S.WALK]))
    out=h.update(torch.tensor([2.]),c,torch.tensor([S.RECOVER]))
    assert torch.equal(out,c) and h.reference.item()==.5 and h.integral.item()==0
    out=h.update(torch.tensor([1.]),c,torch.tensor([S.RAMP]))
    assert out[0,2]<0 and h.integral.item()==0
