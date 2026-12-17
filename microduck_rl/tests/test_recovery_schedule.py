"""Test update boundaries without creating an environment or running training."""
import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    "recovery_schedule", Path(__file__).parents[1] / "scripts/recovery_schedule.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def simulate(start, updates, save_every, eval_every):
    saved, evaluated = [], []

    class FakeRunner:
        def save(self, path, infos=None):
            saved.append(self.current_learning_iteration + 1)

    cls = module.scheduled_runner(FakeRunner, start_update=start, updates=updates,
                                  save_every=save_every, eval_every=eval_every,
                                  evaluate=lambda path, n: evaluated.append(n))
    runner = cls()
    for iteration in range(start, start + updates):
        runner.current_learning_iteration = iteration
        runner.save(f"model_{iteration}.pt")
    runner.save("final_duplicate.pt")  # The base runner saves again on exit.
    return saved, evaluated


def test_exact_thousand_update_evaluation_and_no_duplicate_final():
    saved, evaluated = simulate(0, 5000, 250, 1000)
    assert saved == list(range(250, 5001, 250))
    assert evaluated == [1000, 2000, 3000, 4000, 5000]


def test_resume_and_partial_final():
    saved, evaluated = simulate(1000, 1300, 250, 1000)
    assert saved == [1250, 1500, 1750, 2000, 2250, 2300]
    assert evaluated == [2000, 2300]


def test_preflight_and_disabled_evaluation():
    assert simulate(0, 5, 250, 5) == ([5], [5])
    assert simulate(0, 5, 250, 0) == ([5], [])
