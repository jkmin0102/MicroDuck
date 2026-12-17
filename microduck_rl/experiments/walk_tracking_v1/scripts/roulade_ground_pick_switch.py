"""State gates for frozen roulade, optional walking, and GroundPick policies."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class SequenceConfig:
    roll_progress_deg: float = 300.
    stand_height_m: float = .10
    stand_tilt_deg: float = 20.
    stand_ang_speed: float = 1.5
    stand_hold_s: float = .5
    preparation_min_s: float = 1.
    pick_period_s: float = 4.
    hold_phase: float = .9
    walk_duration_s: float = 0.
    walk_speed_m_s: float = .2
    stop_speed_m_s: float = .05


class RouladeGroundPickSwitch:
    ROLL, SETTLE, PICK, HOLD = range(4)
    WALK_READY, WALK, STOP = range(4, 7)
    NAMES = ("ROLL", "SETTLE_STAND", "GROUND_PICK", "HOLD_STAND",
             "WALK_READY", "WALK", "STOP_WALK")

    def __init__(self, n, device, dt, cfg=SequenceConfig()):
        self.cfg, self.dt = cfg, dt
        self.mode = torch.zeros(n, dtype=torch.long, device=device)
        self.stable_steps = torch.zeros_like(self.mode)
        self.pick_steps = torch.zeros_like(self.mode)
        self.settle_steps = torch.zeros_like(self.mode)
        self.walk_steps = torch.zeros_like(self.mode)
        if not all(math.isfinite(v) for v in (dt, cfg.walk_duration_s, cfg.walk_speed_m_s, cfg.stop_speed_m_s)) or dt <= 0:
            raise ValueError("Walking parameters and dt must be finite; dt must be positive")
        if cfg.walk_duration_s < 0 or cfg.walk_speed_m_s <= 0 or cfg.stop_speed_m_s <= 0:
            raise ValueError("Invalid walking duration or speed")
        self.period_steps = round(cfg.pick_period_s / dt)
        if self.period_steps < 1 or not math.isclose(self.period_steps * dt, cfg.pick_period_s):
            raise ValueError("GroundPick period must be an integer number of control steps")
        if not .8 <= cfg.hold_phase < 1.:
            raise ValueError("Hold phase must be inside the trained standing interval [0.8, 1)")

    def reset(self):
        self.mode.zero_(); self.stable_steps.zero_(); self.pick_steps.zero_(); self.settle_steps.zero_()
        self.walk_steps.zero_()

    def update(self, progress_deg, head_latch, height, tilt, ang_speed, both_feet, joint_speed=None, lin_speed=None):
        # Called before action selection: entry gets phase 0 for a full control tick.
        picking = self.mode == self.PICK
        self.pick_steps[picking] += 1
        self.mode[picking & (self.pick_steps >= self.period_steps)] = self.HOLD
        settling = self.mode == self.SETTLE
        self.settle_steps[settling] += 1
        completed = (progress_deg >= self.cfg.roll_progress_deg) & head_latch
        stable = ((height >= self.cfg.stand_height_m) & (tilt <= self.cfg.stand_tilt_deg)
                  & (ang_speed <= self.cfg.stand_ang_speed) & both_feet)
        if joint_speed is not None:
            stable &= joint_speed <= .5
        ready = self.mode == self.WALK_READY
        stopping = self.mode == self.STOP
        walking = self.mode == self.WALK
        if self.cfg.walk_duration_s > 0:
            if lin_speed is None:
                raise ValueError("Walking sequence requires measured horizontal speed")
            stable &= lin_speed <= self.cfg.stop_speed_m_s
        self.stable_steps = torch.where((((self.mode == self.ROLL) & completed) | settling | ready | stopping) & stable,
                                        self.stable_steps + 1, 0)
        confirmed = self.stable_steps >= math.ceil(self.cfg.stand_hold_s / self.dt)
        enter_settle = (self.mode == self.ROLL) & confirmed
        self.mode[enter_settle] = self.WALK_READY if self.cfg.walk_duration_s > 0 else self.SETTLE
        self.stable_steps[enter_settle] = 0
        enter_walk = ready & confirmed
        self.mode[enter_walk] = self.WALK
        self.walk_steps[walking] += 1
        self.mode[walking & (self.walk_steps >= math.ceil(self.cfg.walk_duration_s / self.dt))] = self.STOP
        enter_prepare = stopping & confirmed
        self.mode[enter_prepare] = self.SETTLE
        self.stable_steps[enter_walk | enter_prepare] = 0
        enter = settling & confirmed & (self.settle_steps >= math.ceil(self.cfg.preparation_min_s / self.dt))
        self.mode[enter] = self.PICK
        self.pick_steps[enter] = 0
        # Keep all 200 actions of the 4s maneuver, then hold inside the standing
        # interval. Freezing at .995 anticipates the next descent and crouches.
        phase = self.pick_steps.clamp(max=self.period_steps - 1).float() / self.period_steps
        phase = torch.where((self.mode == self.HOLD) | (self.mode == self.SETTLE), self.cfg.hold_phase, phase)
        return phase, enter
