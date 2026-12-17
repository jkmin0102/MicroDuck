import importlib.util
from pathlib import Path
import pytest
import torch
from mjlab.utils.buffers import DelayBuffer

spec = importlib.util.spec_from_file_location("recovery_snapshot", Path(__file__).parents[1] / "scripts/recovery_snapshot.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_delay_history_from_different_times_and_worlds_can_be_batched():
    source = DelayBuffer(min_lag=0, max_lag=3, batch_size=5, device="cpu", update_period=7)
    saved, expected = [], []
    for t in range(9):
        source.append(torch.arange(5).float()[:, None] + 10 * t)
        source.compute()
        if t in (4, 8):
            saved.append(m.capture_delay(source, [2]))
            expected.append(torch.stack([source._buffer[lag][2].clone() for lag in range(4)]))
    combined = m.combine([{"schema": 1, "layout": {}, "state": s} for s in saved])["state"]
    target = DelayBuffer(min_lag=0, max_lag=3, batch_size=2, device="cpu", update_period=7)
    m.restore_delay(target, combined, "cpu")
    for lag in range(4):
        assert torch.equal(target._buffer[lag], torch.stack([e[lag] for e in expected]))
    target.append(torch.tensor([[111.], [222.]]))
    assert target._buffer[0].flatten().tolist() == [111., 222.]
    assert torch.equal(target._buffer[1], torch.stack([e[0] for e in expected]))


def test_nonfinite_state_is_rejected_and_layouts_cannot_be_mixed():
    with pytest.raises(ValueError, match="Non-finite"):
        m.assert_finite({"qpos": torch.tensor([float("nan")])})
    with pytest.raises(AssertionError):
        m.combine([{"schema": 1, "layout": {"nq": n}, "state": {"x": torch.zeros(1)}} for n in (1, 2)])
