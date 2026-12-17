import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch
import mjlab_microduck.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg
from mjlab_microduck.tasks import mdp

ROOT = Path(__file__).parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_new_task_preserves_rewards_and_invariants():
    base = load_env_cfg("Mjlab-RecoveryDiscovery-Flat-MicroDuck")
    cfg = load_env_cfg("Mjlab-RecoveryFailure-Flat-MicroDuck")
    walk = load_env_cfg("Mjlab-VelStand-Flat-MicroDuck")
    assert cfg.rewards == base.rewards
    assert cfg.observations == base.observations and cfg.actions == base.actions
    assert cfg.scene.entities["robot"].spec_fn is walk.scene.entities["robot"].spec_fn
    assert "nan_state" in cfg.terminations and "expand_bam_friction_fields" in cfg.events
    assert list(cfg.events)[-1] == "failure_states"
    assert cfg.events["failure_states"].params["probability"] == .4
    ground = cfg.events["set_ground_state"].params
    assert ground["face_down_prob"] * .6 == pytest.approx(.25)
    assert ground["face_up_prob"] * .6 == pytest.approx(.25)
    assert load_env_cfg("Mjlab-RecoveryFailure-Flat-MicroDuck", play=True).events["failure_states"].params["probability"] == 0
    assert "failure_states" not in load_env_cfg("Mjlab-RecoveryDiscovery-Flat-MicroDuck").events


def test_split_keeps_all_rounds_and_phases_of_one_world_together():
    split = module("prepare_failure_recovery").grouped_split
    records = [{"id": f"{r}_{e}", "env": e} for r in range(4) for e in range(8)]
    train, val, worlds = split(records)
    assert set(train).isdisjoint(val) and len(train) + len(val) == len(records)
    assert all(int(i.split('_')[1]) in worlds for i in val)
    assert all(int(i.split('_')[1]) not in worlds for i in train)


def test_prepared_bank_contains_only_training_ids():
    p = ROOT / "logs/recovery_datasets/failure_recovery_v1/dataset.json"
    if not p.exists():
        pytest.skip("Local collected dataset not available")
    d = json.loads(p.read_text())
    bank = torch.load(d['train_bank'], weights_only=True)
    assert set(bank['case_ids']) == set(d['train_ids'])
    assert set(bank['case_ids']).isdisjoint(d['validation_ids'])
    assert len(bank['qpos']) == 2 * len(d['train_ids'])


def test_retention_blocks_bad_checkpoint_and_stops_on_two_strikes():
    cls = module("failure_progress").FailureProgress
    p = cls()
    result = {"retention": {w: {k: 100. for k in ("standing", "sitting", "face_down", "face_up", "flat_back")}
                            for w in ("original", "connection_physics")},
              "snapshot_validation": {k: {"final_standing_pct": 10.} for k in ("stalled", "entry")}}
    assert p.observe(result, "good", baseline=True)['retained']
    result['retention']['connection_physics']['face_down'] = 50.
    result['snapshot_validation']['stalled']['final_standing_pct'] = 100.
    assert not p.observe(result, "regressed")['stop']
    assert p.observe(result, "regressed_again")['stop']
    assert p.best_checkpoint == "good"


def test_reset_copies_recorded_velocity_without_touching_other_worlds(tmp_path):
    q = torch.tensor([[2., 3., .06, 1., 0., 0., 0., .2]])
    v = torch.arange(7).float()[None]
    bank = {"schema": 1, "split": "train", "qpos": q, "qvel": v,
            "layout": {"joint_names": ['hinge'], "nq": 8, "nv": 7, "nu": 1, "ngeom": 2,
                       "step_dt": .02, "physics_dt": .005}}
    path = tmp_path / "bank.pt"
    torch.save(bank, path)
    robot = SimpleNamespace(joint_names=['hinge'], data=SimpleNamespace(indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7))))
    class Scene(dict):
        env_origins = torch.tensor([[0., 0., 0.], [5., 6., 0.]])
    raw = SimpleNamespace(device='cpu', num_envs=2, step_dt=.02, physics_dt=.005,
                          scene=Scene(robot=robot), sim=SimpleNamespace(
                              mj_model=SimpleNamespace(nq=8, nv=7, nu=1, ngeom=2),
                              data=SimpleNamespace(qpos=torch.zeros(2,8), qvel=torch.zeros(2,7))))
    mdp.reset_from_failure_bank(raw, torch.tensor([1]), str(path), 1., 0.)
    assert torch.equal(raw.sim.data.qvel[1], v[0])
    assert raw.sim.data.qpos[1,:3].tolist() == pytest.approx([5.,6.,.06])
    assert not raw.sim.data.qpos[0].any() and raw._failure_bank_last_index.tolist() == [-1,0]
    assert torch.equal(raw.sim.data.qpos[1,3:], q[0,3:])
    raw.sim.mj_model.ngeom = 3
    del raw._failure_bank_cache
    with pytest.raises(ValueError, match="layout"):
        mdp.reset_from_failure_bank(raw, torch.tensor([1]), str(path), 1., 0.)
