"""Opt-in outer heading PI controller; no changes to learned actor actions/weights.

Prototype uses simulator heading_w, an ideal heading measurement. Real deployment
requires a separately validated heading estimator. Only positive straight-forward
commands are corrected. Explicit turns, strafing, reversing and stop pass through.
"""
from dataclasses import dataclass
import torch
from evaluate_walk_low_pose import LowPosePolicy
from recovery_switch import RecoverySwitch

@dataclass(frozen=True)
class HeadingHoldConfig:
    kp: float = 1.5
    ki: float = .15
    max_correction: float = .4
    max_integral_correction: float = .15

class HeadingHold:
    def __init__(self,n,device,dt,cfg=HeadingHoldConfig()):
        self.cfg,self.dt=cfg,dt
        self.reference=torch.zeros(n,device=device)
        self.integral=torch.zeros(n,device=device)
        self.active=torch.zeros(n,device=device,dtype=torch.bool)
        self.enabled=torch.ones(n,device=device,dtype=torch.bool)
        self.last_error=torch.zeros(n,device=device)
        self.last_correction=torch.zeros(n,device=device)
    def reset(self):
        self.reference.zero_();self.integral.zero_();self.active.zero_();self.last_error.zero_();self.last_correction.zero_()
    def update(self,heading,command,mode):
        straight=self.enabled&(command[:,0]>1e-6)&(command[:,1].abs()<1e-6)&(command[:,2].abs()<1e-6)
        walking=mode==RecoverySwitch.WALK
        acquire=straight&~self.active&walking
        self.reference[acquire]=heading[acquire]
        self.integral[~straight|acquire|(mode==RecoverySwitch.RECOVER)]=0.
        self.active=(self.active|acquire)&straight
        error=torch.atan2(torch.sin(self.reference-heading),torch.cos(self.reference-heading))
        use=self.active&(mode!=RecoverySwitch.RECOVER)
        proposed=(self.integral+self.cfg.ki*self.dt*error).clamp(-self.cfg.max_integral_correction,self.cfg.max_integral_correction)
        unsaturated=self.cfg.kp*error+proposed
        unwind=error*unsaturated<0
        integrate=use&walking&((unsaturated.abs()<=self.cfg.max_correction)|unwind)
        self.integral=torch.where(integrate,proposed,self.integral)
        correction=(self.cfg.kp*error+self.integral).clamp(-self.cfg.max_correction,self.cfg.max_correction)
        correction=torch.where(use,correction,0.)
        self.last_error=torch.where(self.active,error,0.);self.last_correction=correction
        result=command.clone();result[:,2]+=correction
        return result

class HeadingHoldPolicy(LowPosePolicy):
    def __init__(self,*args,heading_cfg=HeadingHoldConfig(),**kwargs):
        super().__init__(*args,**kwargs)
        self.heading=HeadingHold(self.raw.num_envs,self.raw.device,self.raw.step_dt,heading_cfg)
    def reset(self):
        super().reset();self.heading.reset()
    def __call__(self,obs):
        requested=self.targets
        self.targets=self.heading.update(self.raw.scene['robot'].data.heading_w,requested,self.switch.mode)
        try:return super().__call__(obs)
        finally:self.targets=requested
