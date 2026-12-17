"""Measured supine recovery and commanded sit/stand before the existing chain."""
import math
import torch
from roulade_ground_pick_switch import RouladeGroundPickSwitch


class FullSequenceSwitch(RouladeGroundPickSwitch):
    RECOVER, SIT_READY, SIT, RISE = range(7, 11)
    NAMES = RouladeGroundPickSwitch.NAMES + ("SUPINE_RECOVERY", "SIT_READY", "SIT", "RISE")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefix_steps = torch.zeros_like(self.mode)
        self.prefix_stable = torch.zeros_like(self.mode)
        self.roll_started = torch.zeros_like(self.mode, dtype=torch.bool)
        self.reset()

    def reset(self):
        super().reset()
        self.mode.fill_(self.RECOVER)
        self.prefix_steps.zero_()
        self.prefix_stable.zero_()
        self.roll_started.zero_()

    def update(self, progress_deg, head_latch, height, tilt, ang_speed, both_feet,
               joint_speed=None, lin_speed=None, knee_flexion=None):
        before = self.mode.clone()
        phase, enter = super().update(progress_deg, head_latch, height, tilt, ang_speed,
                                     both_feet, joint_speed, lin_speed)
        prefix = before >= self.RECOVER
        self.prefix_steps[prefix] += 1
        standing = ((height >= self.cfg.stand_height_m) & (tilt <= self.cfg.stand_tilt_deg)
                    & (ang_speed <= self.cfg.stand_ang_speed) & both_feet)
        if joint_speed is not None:
            standing &= joint_speed <= .5
        if lin_speed is not None:
            standing &= lin_speed <= self.cfg.stop_speed_m_s
        seated = ((height >= .04) & (height <= .08) & (tilt <= 20.) & (ang_speed <= 1.5))
        if knee_flexion is None:
            raise ValueError("Sitting confirmation requires both measured knee angles")
        seated &= knee_flexion >= .9
        if joint_speed is not None:
            seated &= joint_speed <= .5
        if lin_speed is not None:
            seated &= lin_speed <= self.cfg.stop_speed_m_s
        stable = torch.where(before == self.SIT, seated, standing)
        self.prefix_stable = torch.where(prefix & stable, self.prefix_stable + 1, 0)
        confirmed = self.prefix_stable >= math.ceil(self.cfg.stand_hold_s / self.dt)
        # The learned sit/stand target ramps take two seconds. Do not truncate
        # them just because a posture threshold is crossed momentarily.
        for source, target, minimum_s in ((self.RECOVER, self.SIT_READY, 0.),
                                          (self.SIT_READY, self.SIT, .25),
                                          (self.SIT, self.RISE, 2.),
                                          (self.RISE, self.ROLL, 2.)):
            change = (before == source) & confirmed & (self.prefix_steps > math.ceil(minimum_s / self.dt))
            self.mode[change] = target
            self.prefix_steps[change] = 0
            self.prefix_stable[change] = 0
        self.roll_started = (before == self.RISE) & (self.mode == self.ROLL)
        return phase, enter
