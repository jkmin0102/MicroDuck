"""Opt-in low-pose detector for the selected walker, without changing v2 gates."""
from dataclasses import dataclass
import torch
from recovery_switch_candidate import PersistentTiltSwitch, capture_with_persistent_timer

@dataclass(frozen=True)
class LowPoseConfig:
    max_height_m: float = .10
    min_tilt_deg: float = 25.
    max_ang_speed: float = .5
    hold_s: float = 1.

class LowPoseSwitch(PersistentTiltSwitch):
    def __init__(self,*args,low_pose=LowPoseConfig(),**kwargs):
        super().__init__(*args,**kwargs)
        self.low_pose=low_pose
        self.low_pose_time=torch.zeros_like(self.fall_time)
        self.low_pose_entries=torch.zeros_like(self.mode)
        self.last_low_pose_enter=torch.zeros_like(self.mode,dtype=torch.bool)

    def reset(self):
        super().reset()
        self.low_pose_time.zero_();self.low_pose_entries.zero_();self.last_low_pose_enter.zero_()

    def update(self,height,tilt,ang_speed):
        before=self.mode.clone()
        fraction,enter,leave=super().update(height,tilt,ang_speed)
        eligible=((before==self.WALK)&(self.mode==self.WALK)&(height<self.low_pose.max_height_m)
                  &(tilt>=self.low_pose.min_tilt_deg)&(ang_speed<=self.low_pose.max_ang_speed))
        self.low_pose_time=torch.where(eligible,self.low_pose_time+self.dt,0.)
        hit=eligible&(self.low_pose_time>=self.low_pose.hold_s-1e-6)
        self.mode[hit]=self.RECOVER;self.stand_time[hit]=0.;self.ramp_time[hit]=0.;self.persistent_time[hit]=0.
        self.low_pose_time[hit]=0.;self.low_pose_entries+=hit.long();self.last_low_pose_enter=hit
        return torch.where(hit,0.,fraction),enter|hit,leave

def capture_low_pose(raw,policy,ids):
    snapshot=capture_with_persistent_timer(raw,policy,ids)
    if isinstance(policy.switch,LowPoseSwitch):
        idx=torch.as_tensor(ids,dtype=torch.long,device=raw.device)
        snapshot['state']['switch']['low_pose_time']=policy.switch.low_pose_time[idx].detach().cpu().clone()
    return snapshot
