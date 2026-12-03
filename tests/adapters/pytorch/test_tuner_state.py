"""state_dict / load_state_dict: a resumed run makes the same decisions as an uninterrupted one."""
import io

import optuna
import pytest
import torch

from autotunenet.adapters.pytorch.adapter import PyTorchHyperParameterAdapter

optuna.logging.set_verbosity(optuna.logging.ERROR)

LOSSES = [2.0, 1.4, 1.1, 1.2, 0.9, 0.95, 0.8, 1.5, 1.6, 0.7, 0.72, 0.69]


def _tuner(lr=1e-3, **kwargs):
    optimizer = torch.optim.Adam(torch.nn.Linear(2, 1).parameters(), lr=lr)
    return optimizer, PyTorchHyperParameterAdapter(optimizer, seed=7, **kwargs)


@pytest.mark.parametrize("kwargs", [{}, {"score": "progress"}])
@pytest.mark.parametrize("stop_at", [1, 4, 7])
def test_resumed_run_makes_the_same_decisions(stop_at, kwargs):
    optimizer, tuner = _tuner(**kwargs)
    for loss in LOSSES:
        tuner.on_epoch_end(metric=-loss)
    expected = [(row["action"], row["next"]["lr"]) for row in tuner.history]

    optimizer, tuner = _tuner(**kwargs)
    for loss in LOSSES[:stop_at]:
        tuner.on_epoch_end(metric=-loss)
    buf = io.BytesIO()
    torch.save({"optimizer": optimizer.state_dict(), "tuner": tuner.state_dict()}, buf)

    buf.seek(0)
    saved = torch.load(buf, weights_only=True)                 # plain values only
    resumed_lr = saved["optimizer"]["param_groups"][0]["lr"]
    optimizer, tuner = _tuner(lr=resumed_lr, **kwargs)         # inferred range would differ: restored instead
    optimizer.load_state_dict(saved["optimizer"])
    tuner.load_state_dict(saved["tuner"])
    for loss in LOSSES[stop_at:]:
        tuner.on_epoch_end(metric=-loss)
    got = [(row["action"], row["next"]["lr"]) for row in tuner.history]
    assert [a for a, _ in got] == [a for a, _ in expected]
    assert [lr for _, lr in got] == pytest.approx([lr for _, lr in expected])
