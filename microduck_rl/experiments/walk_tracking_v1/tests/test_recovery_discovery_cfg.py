"""Regression checks for the isolated recovery discovery experiment."""
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg
from mjlab_microduck.tasks.microduck_recovery_env_cfg import make_microduck_recovery_env_cfg


def test_discovery_cannot_silently_reenable_polish_or_pushes():
    cfg = load_env_cfg("Mjlab-RecoveryDiscovery-Flat-MicroDuck")
    assert "nan_state" in cfg.terminations
    assert "time_out" in cfg.terminations
    assert "push_robot" not in cfg.events
    assert not any("reward_name" in t.params or "command_name" in t.params
                   for t in cfg.curriculum.values())
    assert all(t.params["event_name"] in cfg.events for t in cfg.curriculum.values())


def test_keeps_obs_and_physics_contract_without_mutating_standup():
    base = make_microduck_standup_env_cfg()
    discovery = make_microduck_recovery_env_cfg()
    after = make_microduck_standup_env_cfg()
    assert list(discovery.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert discovery.scene.entities["robot"].spec_fn is base.scene.entities["robot"].spec_fn
    assert "expand_bam_friction_fields" in discovery.events
    assert base.rewards["body_ang_vel"].weight == after.rewards["body_ang_vel"].weight == -.05
    assert "push_robot" in after.events
    assert "action_rate_weight" in after.curriculum
    for name in ("head_pose", "body_pose"):
        assert 0 < discovery.commands[name].zero_command_prob < 1
        assert any(lo < hi for lo, hi in discovery.commands[name].ranges)
    for name in ("gentle_rise", "pose_stand_l1", "height_stand_l1"):
        assert discovery.rewards[name].weight > 0  # self-negating penalties
    for name in ("action_rate_l2", "body_ang_vel", "self_collisions"):
        assert discovery.rewards[name].weight < 0
