"""Supine bridge geometry, task isolation, and evaluation-driven retention."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_recovery_env_cfg import make_microduck_recovery_env_cfg
from mjlab_microduck.tasks.microduck_supine_env_cfg import make_microduck_supine_env_cfg


def spawn(monkeypatch, minimum, maximum, flat=0., fd=0.):
    n = 1024
    env = SimpleNamespace(device="cpu", scene={"robot": object()},
                          sim=SimpleNamespace(data=SimpleNamespace(
                              qpos=torch.zeros(n, 21), qvel=torch.ones(n, 20))))
    monkeypatch.setattr(mdp, "_env_origin_z", lambda e, ids: torch.zeros(len(ids)))
    monkeypatch.setattr(mdp, "_servo_joint_ids", lambda e, a: list(range(14)))
    torch.manual_seed(42)
    mdp.set_random_ground_state(env, torch.arange(n), face_up_prob=1-fd,
                               face_down_prob=fd, sitting_prob=0, standing_prob=0,
                               face_up_roll_min=math.radians(minimum),
                               face_up_roll_max=math.radians(maximum), face_up_flat_prob=flat)
    return env.sim.data


@pytest.mark.parametrize("angle,expected", [(0, 1), (90, 0), (180, -1)])
def test_long_axis_roll_endpoints(monkeypatch, angle, expected):
    data = spawn(monkeypatch, angle, angle)
    w, x, y, z = data.qpos[:, 3:7].T
    assert torch.allclose(data.qpos[:, 3:7].norm(dim=1), torch.ones(1024), atol=1e-6)
    assert torch.allclose(2*(x*z-w*y), torch.full((1024,), float(expected)), atol=1e-6)
    assert torch.allclose(1-2*(x*x+y*y), torch.zeros(1024), atol=1e-6)
    assert torch.count_nonzero(data.qvel[:, :6]) == 0


def test_bridge_interval_and_exact_back_bucket(monkeypatch):
    data = spawn(monkeypatch, 135, 180, flat=.2)
    w, x, y, z = data.qpos[:, 3:7].T
    angles = torch.rad2deg(torch.acos((2*(x*z-w*y)).clamp(-1, 1)))
    flat = angles < .1
    assert 150 < flat.sum() < 260
    assert (angles[~flat] >= 135-1e-3).all()
    assert (angles <= 180).all()
    # Both rolling directions, without changing the existing joint coordinates.
    side = 2*(y*z+w*x)
    assert (side[~flat] > 0).sum() > 250 and (side[~flat] < 0).sum() > 250
    assert torch.count_nonzero(data.qpos[:, 7:]) == 0


def test_bridge_options_do_not_rotate_face_down_bucket(monkeypatch):
    data = spawn(monkeypatch, 135, 180, flat=.2, fd=1.)
    w, x, y, z = data.qpos[:, 3:7].T
    assert torch.allclose(2*(x*z-w*y), -torch.ones(1024), atol=1e-6)


def test_task_changes_only_spawn_distribution():
    base, new = make_microduck_recovery_env_cfg(), make_microduck_supine_env_cfg()
    assert {k: t.weight for k, t in new.rewards.items()} == {k: t.weight for k, t in base.rewards.items()}
    assert list(new.observations['actor'].terms) == list(base.observations['actor'].terms)
    assert 'nan_state' in new.terminations and 'expand_bam_friction_fields' in new.events
    assert all(t.params.get('event_name') != 'set_ground_state' for t in new.curriculum.values())
    assert new.events['set_ground_state'].params['face_down_prob'] == .3
    assert base.events['set_ground_state'].params.get('face_up_roll_min', 0) == 0


spec = importlib.util.spec_from_file_location(
    "supine_curriculum", Path(__file__).parents[1] / "scripts/supine_curriculum.py")
controller = importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name] = controller
spec.loader.exec_module(controller)


def scores(fd=100, sitting=98, standing=100, back=0):
    return {k: {'final_held_pct': v} for k, v in
            dict(face_down=fd, sitting=sitting, standing=standing, face_up=back).items()}


def test_advancement_requires_boundary_and_retention():
    p = controller.SupineProgress()
    p.observe(scores(), scores(back=0), scores(back=79), 'a.pt')
    assert p.angle == 150
    p.observe(scores(fd=90), scores(back=5), scores(back=100), 'bad.pt')
    assert p.angle == 150 and p.best_checkpoint == 'a.pt'
    result = p.observe(scores(fd=94.999999), scores(back=5), scores(back=80), 'good.pt')
    assert p.angle == 135 and p.retention_strikes == 0 and result['retained']


def test_two_regressions_stop_and_keep_protected_checkpoint():
    p = controller.SupineProgress()
    p.observe(scores(), scores(back=0), scores(back=0), 'source.pt')
    assert not p.observe(scores(fd=90), scores(back=100), scores(back=100), 'bad1.pt')['stop']
    assert p.observe(scores(fd=90), scores(back=100), scores(back=100), 'bad2.pt')['stop']
    assert p.best_checkpoint == 'source.pt'
    restored = controller.SupineProgress(**p.to_dict())
    assert restored.retention_strikes == 2 and restored.stage == p.stage


def test_fully_supine_stage_does_not_advance_past_end():
    p = controller.SupineProgress(stage=len(controller.STAGES)-1)
    p.observe(scores(back=100), scores(back=100), scores(back=100), 'solved.pt')
    assert p.angle == 0
