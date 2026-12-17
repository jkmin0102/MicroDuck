import re

import numpy as np

from mjlab_microduck.tasks.microduck_tyranno_tail_tap_env_cfg import (
    BALL_MASS,
    BALL_RADIUS,
    TAIL_BALL_GEOMS,
    make_tyranno_tail_tap_cfg,
)


def test_tail_tap_scene_preserves_body_policy_contract():
    cfg = make_tyranno_tail_tap_cfg(4, 42)
    observed = cfg.observations["actor"].terms["joint_pos"].params["asset_cfg"].joint_names
    actions = cfg.actions["joint_pos"].actuator_names
    assert len(actions) == 14
    assert tuple(observed) == tuple(actions)
    assert not any(name.startswith(("tiny_arm_", "spiral_tail_", "passive_")) for name in actions)
    assert list(cfg.events).index("place_tap_ball") > list(cfg.events).index("reset_base")
    assert cfg.scene.entities["ball"].init_state.pos[2] == BALL_RADIUS


def test_tail_and_other_contact_sensors_are_disjoint_and_complete():
    cfg = make_tyranno_tail_tap_cfg(4, 42)
    sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
    spec = cfg.scene.entities["robot"].spec_fn()
    collidable = [geom.name for geom in spec.geoms if geom.contype or geom.conaffinity]
    assert all(collidable) and len(set(collidable)) == len(collidable)
    assert any(re.fullmatch(TAIL_BALL_GEOMS, name) for name in collidable)
    for name in collidable:
        tail = re.fullmatch(sensors["tail_ball"].primary.pattern, name) is not None
        other = re.escape(name) in sensors["ball_other_robot"].primary.pattern
        assert tail != other


def test_ball_has_the_configured_radius_and_mass():
    cfg = make_tyranno_tail_tap_cfg(4, 42)
    model = cfg.scene.entities["ball"].spec_fn().compile()
    np.testing.assert_allclose(model.geom("ball_geom").size[0], BALL_RADIUS)
    np.testing.assert_allclose(model.body("ball").mass[0], BALL_MASS)


def test_open_loop_recoil_is_hardware_realizable_and_respects_pwm_latency():
    from types import SimpleNamespace

    import torch
    from scripts.train_tyranno_tail_tap import CUE_TIME, DYNAMIC_START, READY, TapMotion

    commands = {}

    class Robot:
        def find_joints(self, names, preserve_order):
            return names, ()

        def set_joint_position_target(self, values, joint_ids):
            commands[joint_ids] = values

    params = torch.as_tensor(np.tile(DYNAMIC_START, (2, 1)), dtype=torch.float32)
    motion = TapMotion(SimpleNamespace(scene={"robot": Robot()}), params)
    # Oracle contact force is ignored in default hardware-realizable mode.
    motion.observe_contact(READY + CUE_TIME + .08, torch.tensor([.04, 0.]))
    assert motion.contact_time.isinf().all()

    obs = {"actor": torch.zeros(2, 61)}
    # Step 1 queues command (1-step 20 ms PWM latency); step 2 applies it.
    motion.command(lambda obs: obs["actor"], obs, READY + CUE_TIME + .40)
    assert torch.allclose(commands[motion.joint_ids], torch.zeros(2, 2))
    assert torch.allclose(obs["actor"][:, 48:], torch.zeros(2, 13))
    motion.command(lambda obs: obs["actor"], obs, READY + CUE_TIME + .42)
    # Open-loop timed recoil lifts tail and swings arms symmetrically across both envs
    # without injecting an unwired yaw command into the standing body policy.
    strike = commands[motion.joint_ids]
    assert (strike[:, 0] > 0.).all()
    assert torch.allclose(obs["actor"][:, 48:], torch.zeros(2, 13))
    assert (commands[motion.arm_ids][:, 0] < 0.).all() and (commands[motion.arm_ids][:, 1] > 0.).all()


def test_realistic_tyranno_physics_has_zero_initial_penetration_and_real_masses():
    import mujoco
    from mjlab_microduck.robot.microduck_constants import HOME_FRAME, get_allcollisions_spec

    cfg = make_tyranno_tail_tap_cfg(1, 42)
    model = cfg.scene.entities["robot"].spec_fn().compile()
    data = mujoco.MjData(model)
    for jname, jval in HOME_FRAME.joint_pos.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = jval
    mujoco.mj_forward(model, data)

    # Zero initial self-collision/penetration at HOME_FRAME (neck vs jaw fixed).
    assert data.ncon == 0
    # Realistic added mass includes +30 g head shell, 16 g XIAO+BEC+plate, 7.5 g mounts, 8.5 g drives, 15.5 g tail.
    base_mass = get_allcollisions_spec().compile().body_mass.sum()
    assert model.body_mass.sum() - base_mass > 0.110
    # Tendons have realistic cable stiffness, damping, and guide friction.
    assert model.ntendon == 4
    assert (model.tendon_stiffness >= 500.0).all()
    assert (model.tendon_damping > 0.0).all()
    assert (model.tendon_frictionloss > 0.0).all()
    # Tail ribs use frictional contact (condim=3), not frictionless condim=1.
    tail_geoms = [g for g in range(model.ngeom)
                  if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("spiral_tail_link_")]
    assert tail_geoms and all(model.geom_condim[g] == 3 for g in tail_geoms)
