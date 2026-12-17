"""Opt-in persistent-tilt detector. Baseline hard fall / recovery gates unchanged."""
from dataclasses import dataclass
import torch
from recovery_switch import RecoverySwitch, SwitchConfig
from recovery_snapshot import capture as baseline_capture


@dataclass(frozen=True)
class PersistentTiltConfig:
    tilt_deg: float = 35.
    max_ang_speed: float = .5
    hold_s: float = 1.


class PersistentTiltSwitch(RecoverySwitch):
    def __init__(self, num_envs, device, dt, cfg=SwitchConfig(), persistent=PersistentTiltConfig()):
        super().__init__(num_envs, device, dt, cfg)
        self.persistent = persistent
        self.persistent_time = torch.zeros_like(self.fall_time)
        self.persistent_entries = torch.zeros_like(self.mode)
        self.last_persistent_enter = torch.zeros_like(self.mode, dtype=torch.bool)

    def reset(self):
        super().reset()
        self.persistent_time.zero_()
        self.persistent_entries.zero_()
        self.last_persistent_enter.zero_()

    def update(self, height, tilt, ang_speed):
        before = self.mode.clone()
        fraction, enter, leave = super().update(height, tilt, ang_speed)
        eligible = ((before == self.WALK) & (self.mode == self.WALK)
                    & (tilt >= self.persistent.tilt_deg)
                    & (ang_speed <= self.persistent.max_ang_speed))
        self.persistent_time = torch.where(eligible, self.persistent_time + self.dt, 0.)
        soft_enter = eligible & (self.persistent_time >= self.persistent.hold_s - 1e-6)
        self.mode[soft_enter] = self.RECOVER
        self.stand_time[soft_enter] = 0.
        self.ramp_time[soft_enter] = 0.
        self.persistent_time[soft_enter] = 0.
        self.last_persistent_enter = soft_enter
        self.persistent_entries += soft_enter.long()
        fraction = torch.where(soft_enter, 0., fraction)
        return fraction, enter | soft_enter, leave


def capture_with_persistent_timer(raw, policy, ids):
    snapshot = baseline_capture(raw, policy, ids)
    if isinstance(policy.switch, PersistentTiltSwitch):
        idx = torch.as_tensor(ids, dtype=torch.long, device=raw.device)
        snapshot['state']['switch']['persistent_time'] = policy.switch.persistent_time[idx].detach().cpu().clone()
    return snapshot
