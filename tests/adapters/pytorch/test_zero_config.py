"""The adapter with no search space: inferred ranges and the benchmark's defaults."""
import math

import optuna
import pytest
import torch

from autotunenet.adapters.pytorch.adapter import PyTorchHyperParameterAdapter, infer_space
from autotunenet.bayesian_optimizer import BayesianOptimizer
from autotunenet.parameters import ParameterSpace

optuna.logging.set_verbosity(optuna.logging.ERROR)


def _opt(**kwargs):
    return torch.optim.AdamW(torch.nn.Linear(2, 1).parameters(), **{"lr": 1e-3, **kwargs})


def test_only_the_optimizer_is_needed():
    optimizer = _opt()
    tuner = PyTorchHyperParameterAdapter(optimizer, seed=0)
    space = tuner.autotune_optimizer.param_space
    assert space.space == {"lr": (1e-5, 1e-2)} and space.is_log("lr")
    assert (tuner.warmup_epochs, tuner.max_delta) == (2, 0.5)
    assert tuner.autotune_optimizer.n_startup_trials == 3

    for loss in [2.0, 1.5, 1.2, 1.0, 0.9]:
        tuner.on_epoch_end(metric=-loss)
    assert [row["action"] for row in tuner.history] == ["warmup", "warmup", "start", "accept", "accept"]
    assert optimizer.param_groups[0]["lr"] != 1e-3


def test_weight_decay_can_be_tuned_too():
    space = infer_space(_opt(weight_decay=0.01), tune=["lr", "weight_decay"]).space
    assert space["weight_decay"] == pytest.approx((1e-4, 0.1))


@pytest.mark.parametrize("tune, message", [
    (["momentum"], "Cannot infer"),
    (["weight_decay"], "is 0"),
    (["betas"], "Cannot infer"),
])
def test_ranges_that_cannot_be_inferred_say_why(tune, message):
    with pytest.raises(ValueError, match=message):
        infer_space(_opt(weight_decay=0.0), tune=tune)


def test_tune_is_rejected_next_to_an_explicit_optimizer():
    bo = BayesianOptimizer(ParameterSpace({"lr": {"low": 1e-4, "high": 1e-1, "log": True}}))
    with pytest.raises(ValueError, match="tune applies only"):
        PyTorchHyperParameterAdapter(_opt(), bo, tune=["lr"])


def test_progress_score_tells_tpe_the_improvement_and_the_guard_the_level():
    tuner = PyTorchHyperParameterAdapter(_opt(), seed=0, warmup_epochs=0, score="progress")
    for loss in [1.0, 0.8, 0.6]:
        tuner.on_epoch_end(metric=-loss)
    values = [t.value for t in tuner.autotune_optimizer.study.trials if t.value is not None]
    assert values == pytest.approx([(-0.8 + 1.0) / 1.0, (-0.6 + 0.8) / 0.8])
    assert [s for _, s in tuner.autotune_optimizer.history] == pytest.approx([-0.8, -0.7])   # smoothed levels


def test_history_window_keeps_only_recent_trials():
    bo = BayesianOptimizer(ParameterSpace({"lr": {"low": 1e-4, "high": 1e-1, "log": True}}),
                           seed=0, n_startup_trials=1, history_window=3)
    for i in range(8):
        bo.observe(bo.suggest(), score=-1.0 + 0.01 * i)
    bo.suggest()
    completed = [t for t in bo.study.trials if t.value is not None]
    assert len(completed) == 3
    assert completed[-1].value == pytest.approx(-0.93)
    with pytest.raises(ValueError, match="history_window"):
        BayesianOptimizer(ParameterSpace({"lr": (1e-3, 1e-2)}), n_startup_trials=3, history_window=3)


def test_history_to_csv_has_one_column_per_setting(tmp_path):
    tuner = PyTorchHyperParameterAdapter(_opt(), seed=0, warmup_epochs=1)
    for loss in [1.0, 0.9, float("nan")]:
        tuner.on_epoch_end(metric=-loss)
    tuner.history_to_csv(tmp_path / "h.csv")
    header, *rows = (tmp_path / "h.csv").read_text().splitlines()
    assert header.split(",")[-2:] == ["ran_lr", "next_lr"]
    assert [r.split(",")[3] for r in rows] == ["warmup", "start", "rollback"]
    assert tuner.history[-1]["reason"] == "nan" and math.isnan(tuner.history[-1]["metric"])
