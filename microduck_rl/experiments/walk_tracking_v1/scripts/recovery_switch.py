"""Inference-only hysteresis for walking / recovery; no joint trajectories."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class SwitchConfig:
    fall_tilt_deg: float = 50.
    fall_height_m: float = .075
    fall_confirm_s: float = .10
    stand_tilt_deg: float = 20.
    stand_height_m: float = .10
    stand_ang_speed: float = 1.5
    stand_hold_s: float = 1.
    ramp_s: float = 1.


class RecoverySwitch:
    WALK, RECOVER, RAMP = 0, 1, 2
    NAMES = ("WALK", "RECOVER", "RAMP")

    def __init__(self, num_envs, device, dt, cfg=SwitchConfig()):
        self.cfg, self.dt = cfg, dt
        self.mode = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.fall_time = torch.zeros(num_envs, device=device)
        self.stand_time = torch.zeros_like(self.fall_time)
        self.ramp_time = torch.zeros_like(self.fall_time)

    def reset(self):
        for value in (self.mode, self.fall_time, self.stand_time, self.ramp_time):
            value.zero_()

    def update(self, height, tilt, ang_speed):
        c = self.cfg
        fallen = (tilt > c.fall_tilt_deg) | (height < c.fall_height_m)
        self.fall_time = torch.where(fallen, self.fall_time + self.dt, 0.)
        enter = (self.mode != self.RECOVER) & (self.fall_time >= c.fall_confirm_s - 1e-6)
        self.mode[enter] = self.RECOVER
        self.stand_time[enter] = 0.
        self.ramp_time[enter] = 0.
        stable = ((height >= c.stand_height_m) & (tilt <= c.stand_tilt_deg)
                  & (ang_speed <= c.stand_ang_speed))
        self.stand_time = torch.where((self.mode == self.RECOVER) & stable,
                                      self.stand_time + self.dt, 0.)
        leave = (self.mode == self.RECOVER) & (self.stand_time >= c.stand_hold_s - 1e-6)
        self.mode[leave] = self.RAMP
        self.ramp_time = torch.where((self.mode == self.RAMP) & ~leave,
                                     self.ramp_time + self.dt, 0.)
        self.mode[(self.mode == self.RAMP) & (self.ramp_time >= c.ramp_s - 1e-6)] = self.WALK
        fraction = torch.where(self.mode == self.WALK, 1.,
                               torch.where(self.mode == self.RAMP,
                                           (self.ramp_time / c.ramp_s).clamp(0., 1.), 0.))
        return fraction, enter, leave
