import math
from types import SimpleNamespace

import torch

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_tyranno_run_env_cfg import (
    BODY_LEAN_DEG,
    make_microduck_tyranno_run_env_cfg,
)


def test_tyranno_run_keeps_policy_joint_order_and_physical_head():
    cfg = make_microduck_tyranno_run_env_cfg()
    robot = cfg.scene.entities["robot"]
    policy_joints = tuple(cfg.actions["joint_pos"].actuator_names)
    assert len(policy_joints) == 14
    assert all(not name.startswith(("passive_", "tiny_arm_", "spiral_tail_")) for name in policy_joints)
    assert tuple(robot.articulation.actuators[0].target_names_expr) == policy_joints
    assert len(robot.articulation.actuators[-1].target_names_expr) == 2
    for group in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            asset = cfg.observations[group].terms[term].params["asset_cfg"]
            assert tuple(asset.joint_names) == policy_joints and asset.preserve_order
    model = robot.spec_fn().compile()
    assert abs(model.body_mass.sum() - .79324318) < 1.e-6
    assert model.geom("tyranno_skull_collision").contype[0] == 1
    assert model.geom("tyranno_lower_jaw_collision").contype[0] == 1
    assert model.ntendon >= 4
    assert cfg.rewards["alternating_flight"].weight > 0.


def test_tyranno_run_leans_forward_only_when_commanded():
    theta = math.radians(BODY_LEAN_DEG)
    plus = [math.sin(theta), 0., -math.cos(theta)]
    minus = [-math.sin(theta), 0., -math.cos(theta)]
    gravity = torch.tensor([plus, minus, [0., 0., -1.], plus])
    command = torch.tensor([[.3, 0., 0.], [.3, 0., 0.], [0., 0., 0.], [0., 0., 0.]])
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=gravity))},
        command_manager=SimpleNamespace(get_command=lambda name: command),
    )
    value = mdp.tyranno_run_balance(env, BODY_LEAN_DEG)
    assert value[0] > value[1]
    assert value[2] > value[3]
    torch.testing.assert_close(value[[0, 2]], torch.ones(2))


def test_tyranno_run_flight_reward_requires_opposite_landing_and_forward_motion():
    class Scene(dict):
        pass

    commands = torch.tensor([[.3, 0., 0.], [.3, 0., 0.], [.3, 0., 0.]])
    sensor = SimpleNamespace(data=SimpleNamespace(found=None))
    scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=torch.tensor(
        [[.3, 0., 0.], [.3, 0., 0.], [.02, 0., 0.]]))))
    scene.sensors = {"feet": sensor}
    env = SimpleNamespace(
        scene=scene,
        command_manager=SimpleNamespace(get_command=lambda name: commands),
        num_envs=3, episode_length_buf=torch.ones(3, dtype=torch.long),
    )
    for tick, contacts in enumerate(([[1, 0]] * 3, [[0, 0]] * 3, [[0, 1], [1, 0], [0, 1]]), start=1):
        env.episode_length_buf.fill_(tick)
        sensor.data.found = torch.tensor(contacts)
        result = mdp.tyranno_run_alternating_flight(env, "feet", .22)
    torch.testing.assert_close(result, torch.tensor([1., 0., 0.]))
    scene["robot"].data.root_link_lin_vel_w = torch.tensor([[.3, 0., .06]] * 3)
    for tick, contacts in enumerate(([[1, 0], [1, 1], [1, 0]], [[0, 0]] * 3), start=1):
        env.episode_length_buf.fill_(tick)
        sensor.data.found = torch.tensor(contacts)
        result = mdp.tyranno_run_alternating_flight(env, "feet", .22, takeoff_bonus=.35)
    torch.testing.assert_close(result, torch.tensor([.35, 0., 0.]))
