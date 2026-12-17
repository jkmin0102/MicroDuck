"""Portable per-world restart states, not bit-exact GPU trajectory recordings.

Preserves physics randomization, BAM state, last actions, observation delays and
cached observations. Future sensor noise/delay draws are freshly sampled. Model
layout and state round trips are checked before a restart is accepted.
"""
import hashlib
import json
import torch
from mjlab.managers.event_manager import RecomputeLevel

DATA_FIELDS = ("qpos", "qvel", "act", "ctrl", "time", "qacc_warmstart",
               "qfrc_applied", "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat")
BAM_FIELDS = ("kp_scale", "kd_scale", "friction_scale", "vin_tensor", "vin_drop_gain", "_prev_motor_torque")
ROBOT_FIELDS = ("encoder_bias", "joint_pos_target", "joint_vel_target", "joint_effort_target")


def layout(raw):
    robot = raw.scene["robot"]
    return {"nq": raw.sim.mj_model.nq, "nv": raw.sim.mj_model.nv,
            "nu": raw.sim.mj_model.nu, "ngeom": raw.sim.mj_model.ngeom,
            "joint_names": list(robot.joint_names), "physics_dt": raw.physics_dt,
            "step_dt": raw.step_dt}


def delay_states(raw):
    for i, actuator in enumerate(raw.scene["robot"].actuators):
        if actuator._delay_buffer is not None:
            yield f"actuator/{i}", actuator._delay_buffer
    for group, terms in raw.observation_manager._group_obs_term_delay_buffer.items():
        for name, buffer in terms.items():
            yield f"observation/{group}/{name}", buffer


def capture_delay(buffer, ids):
    ring = buffer._buffer
    storage = None
    if ring._buffer is not None:
        # All samples use oldest->newest order, even when taken at different
        # timesteps. This permits replaying a mixed batch without pointer drift.
        storage = torch.roll(ring._buffer, -(ring._pointer + 1), 0).transpose(0, 1)[ids].cpu().clone()
    return {"storage": storage, "pushes": ring._num_pushes[ids].cpu().clone(),
            **{k: getattr(buffer, k)[ids].cpu().clone()
               for k in ("_current_lags", "_step_count", "_phase_offsets")}}


def restore_delay(buffer, state, device):
    ring = buffer._buffer
    if state["storage"] is not None:
        storage = state["storage"].to(device).transpose(0, 1).contiguous()
        assert storage.shape[0] == ring._max_len
        ring._buffer = storage
        ring._pointer = ring._max_len - 1
    else:
        ring._buffer = None
        ring._pointer = -1
    ring._num_pushes.copy_(state["pushes"].to(device))
    for k in ("_current_lags", "_step_count", "_phase_offsets"):
        getattr(buffer, k).copy_(state[k].to(device))


def capture(raw, policy, ids):
    ids = torch.as_tensor(ids, dtype=torch.long, device=raw.device)
    robot = raw.scene["robot"]
    take = lambda x: x[ids].detach().cpu().clone()
    state = {"data": {k: take(getattr(raw.sim.data, k)) for k in DATA_FIELDS},
             "model": {k: take(getattr(raw.sim.model, k)) for k in sorted(raw.sim.expanded_fields)},
             "robot": {k: take(getattr(robot.data, k)) for k in ROBOT_FIELDS},
             "actuators": {str(i): {k: take(getattr(a, k)) for k in BAM_FIELDS
                                     if getattr(a, k, None) is not None}
                           for i, a in enumerate(robot.actuators)},
             "actions": {k: take(getattr(raw.action_manager, k))
                         for k in ("action", "prev_action", "prev_prev_action")},
             "imu": take(raw._imu_misalign_quat),
             "delay": {name: capture_delay(b, ids) for name, b in delay_states(raw)},
             "obs": {k: take(v) for k, v in raw.observation_manager.compute().items()},
             "switch": {k: take(getattr(policy.switch, k))
                        for k in ("mode", "fall_time", "stand_time", "ramp_time")},
             "command": take(policy.command)}
    assert_finite(state)
    return {"schema": 1, "layout": layout(raw), "state": state}


def assert_finite(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite snapshot field")
    elif isinstance(value, dict):
        for v in value.values():
            assert_finite(v)


def combine(snapshots):
    if not snapshots:
        raise ValueError("No snapshots")
    assert all(s["layout"] == snapshots[0]["layout"] and s["schema"] == 1 for s in snapshots)
    def join(values):
        if isinstance(values[0], torch.Tensor):
            return torch.cat(values, dim=0)
        if isinstance(values[0], dict):
            assert all(v.keys() == values[0].keys() for v in values)
            return {k: join([v[k] for v in values]) for k in values[0]}
        assert all(v is None for v in values)
        return None
    return {"schema": 1, "layout": snapshots[0]["layout"], "state": join([s["state"] for s in snapshots])}


def restore(raw, policy, snapshot):
    if snapshot["layout"] != layout(raw):
        raise ValueError("Snapshot/model layout or timestep mismatch")
    s = snapshot["state"]
    assert_finite(s)
    assert s["data"]["qpos"].shape[0] == raw.num_envs
    def copy(target, value):
        assert target.shape == value.shape, (target.shape, value.shape)
        target.copy_(value.to(device=raw.device, dtype=target.dtype))
    assert set(s["model"]) == raw.sim.expanded_fields
    for k, v in s["model"].items():
        copy(getattr(raw.sim.model, k), v)
    raw.sim.recompute_constants(RecomputeLevel.set_const)
    # Recompute any non-serialized derived fields, then restore expanded
    # constants too (e.g. body_invweight0). set_const may recalculate those
    # differently from the recorded training/randomization path.
    for k, v in s["model"].items():
        copy(getattr(raw.sim.model, k), v)
    for k, v in s["data"].items():
        copy(getattr(raw.sim.data, k), v)
    robot = raw.scene["robot"]
    for k, v in s["robot"].items():
        copy(getattr(robot.data, k), v)
    for i, fields in s["actuators"].items():
        for k, v in fields.items():
            copy(getattr(robot.actuators[int(i)], k), v)
    raw.action_manager.process_action(s["actions"]["action"].to(raw.device))
    for k, v in s["actions"].items():
        copy(getattr(raw.action_manager, k), v)
    copy(raw._imu_misalign_quat, s["imu"])
    raw.sim.forward()
    raw.sim.sense()
    for name, b in delay_states(raw):
        restore_delay(b, s["delay"][name], raw.device)
    raw.observation_manager._obs_buffer = {k: v.to(raw.device).clone() for k, v in s["obs"].items()}
    raw.obs_buf = raw.observation_manager._obs_buffer
    policy.reset()
    for k, v in s["switch"].items():
        copy(getattr(policy.switch, k), v)
    policy.previous_action = s["actions"]["action"].to(raw.device).clone()
    copy(policy.command, s["command"])
    # Exact initial physical state is mandatory, not assumed from a filename.
    for k in ("qpos", "qvel"):
        assert torch.equal(getattr(raw.sim.data, k).cpu(), s["data"][k]), k
    for k, v in s["model"].items():
        assert torch.equal(getattr(raw.sim.model, k).cpu(), v), k


def physics_health(raw):
    if not torch.isfinite(raw.sim.data.qpos).all() or not torch.isfinite(raw.sim.data.qvel).all():
        raise RuntimeError("Non-finite physical state; batch excluded")
    contacts = int(raw.sim.data.nacon[0])
    constraints = int(raw.sim.data.nefc.max())
    if contacts >= raw.sim.wp_data.naconmax or constraints >= raw.sim.wp_data.njmax:
        raise RuntimeError("Contact/constraint capacity reached; batch excluded")
    return contacts, constraints


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
