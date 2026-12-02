from importlib.resources import files

import optuna
import pytest
import torch

from autotunenet.adapters.pytorch.adapter import PyTorchHyperParameterAdapter
from autotunenet.bayesian_optimizer import BayesianOptimizer
from autotunenet.config.loader import load_config_from_dict
from autotunenet.parameters import ParameterSpace

optuna.logging.set_verbosity(optuna.logging.ERROR)


def _optimizer():
    model = torch.nn.Linear(2, 1)
    return torch.optim.Adam(model.parameters(), lr=0.01)


def _settings(adapter):
    bo, guard = adapter.autotune_optimizer, adapter.autotune_optimizer.guard
    return {
        "tune_n_steps": adapter.tune_n_steps, "warmup_epochs": adapter.warmup_epochs,
        "warmup_metric_threshold": adapter.warmup_metric_threshold, "max_delta": adapter.max_delta,
        "smoothing_window": bo.smoother.window_size, "n_startup_trials": bo.study.sampler._n_startup_trials,
        "max_regression": guard.max_regression, "patience": guard.patience, "cooldown": guard.cooldown,
        "score": adapter.score, "spike_factor": adapter.spike_factor, "history_window": bo.history_window,
    }


def test_packaged_defaults_yaml_matches_the_code_defaults():
    """defaults.yaml must behave exactly like a config that sets only parameter_space."""
    path = str(files("autotunenet.config").joinpath("defaults.yaml"))
    from_file = PyTorchHyperParameterAdapter.from_config(_optimizer(), path, seed=0)
    from autotunenet.factory import build_pytorch_autotunenet
    minimal = build_pytorch_autotunenet(_optimizer(), {"parameter_space": {"lr": [1e-3, 1e-1]}}, seed=0)
    assert _settings(from_file) == _settings(minimal)


def test_warmup_threshold_starts_tuning_once_loss_is_low_enough():
    from autotunenet.factory import build_pytorch_autotunenet
    adapter = build_pytorch_autotunenet(_optimizer(), {
        "parameter_space": {"lr": {"low": 1e-3, "high": 1e-1, "log": True}},
        "tuning": {"warmup_metric_threshold": 0.5},
    }, seed=0)

    for loss in [2.0, 1.0, 0.8]:               # warmup epochs, loss above 0.5
        adapter.on_epoch_end(metric=-loss)
    assert len(adapter.autotune_optimizer.study.trials) == 0

    adapter.on_epoch_end(metric=-0.4)           # loss <= 0.5: tuning starts
    assert len(adapter.autotune_optimizer.study.trials) == 1


@pytest.mark.parametrize("bad", [0, -0.2, True])
def test_non_positive_threshold_rejected_in_config(bad):
    with pytest.raises(ValueError):
        load_config_from_dict({
            "parameter_space": {"lr": [1e-3, 1e-2]},
            "tuning": {"warmup_metric_threshold": bad},
        })


def test_non_positive_threshold_rejected_by_adapter():
    bo = BayesianOptimizer(ParameterSpace({"lr": (1e-3, 1e-2)}), seed=0)
    with pytest.raises(ValueError, match="warmup_metric_threshold"):
        PyTorchHyperParameterAdapter(_optimizer(), bo, warmup_metric_threshold=-0.2)


def test_v1_2_options_are_read_from_the_config():
    from autotunenet.factory import build_pytorch_autotunenet
    adapter = build_pytorch_autotunenet(_optimizer(), {
        "parameter_space": {"lr": {"low": 1e-3, "high": 1e-1, "log": True}},
        "tuning": {"score": "progress", "spike_factor": 4, "max_delta": None},
        "search": {"history_window": 6},
    })
    assert (adapter.score, adapter.spike_factor, adapter.max_delta) == ("progress", 4, None)
    assert adapter.autotune_optimizer.history_window == 6


@pytest.mark.parametrize("section, key, bad", [
    ("tuning", "score", "loss"), ("tuning", "spike_factor", 1), ("search", "history_window", 0)])
def test_v1_2_options_are_validated(section, key, bad):
    with pytest.raises(ValueError, match=key):
        load_config_from_dict({"parameter_space": {"lr": [1e-3, 1e-2]}, section: {key: bad}})
