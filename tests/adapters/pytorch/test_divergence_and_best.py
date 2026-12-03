"""The divergence guard (on_batch_end) and keep_best / restore_best."""
import optuna
import pytest
import torch

from autotunenet.adapters.pytorch.adapter import SPIKE_WINDOW, PyTorchHyperParameterAdapter

optuna.logging.set_verbosity(optuna.logging.ERROR)


def _setup(**kwargs):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    return model, optimizer, PyTorchHyperParameterAdapter(optimizer, seed=0, **kwargs)


def test_batch_hook_does_nothing_without_spike_factor():
    _, optimizer, tuner = _setup()
    assert tuner.on_batch_end(float("nan")) is False
    assert optimizer.param_groups[0]["lr"] == 0.1 and tuner.history == []


def test_a_loss_spike_halves_the_learning_rate_at_once():
    _, optimizer, tuner = _setup(spike_factor=3)
    for _ in range(SPIKE_WINDOW):
        assert tuner.on_batch_end(1.0) is False
    assert tuner.on_batch_end(2.5) is False                  # below 3x the median
    assert tuner.on_batch_end(5.0) is True
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert tuner.batch_cuts == 1 and tuner.history[-1]["action"] == "cut"
    assert tuner.history[-1]["reason"] == "spike"
    assert tuner.on_batch_end(5.0) is False                  # the statistics restart after a cut


def test_a_nan_loss_cuts_even_before_statistics_exist():
    _, optimizer, tuner = _setup(spike_factor=3)
    assert tuner.on_batch_end(float("inf")) is True
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert tuner.history[-1]["reason"] == "nan"


def test_keep_best_needs_the_model():
    optimizer = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    with pytest.raises(ValueError, match="model"):
        PyTorchHyperParameterAdapter(optimizer, keep_best=True)


def test_best_weights_are_restored_on_divergence_with_current_hyperparameters():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    tuner = PyTorchHyperParameterAdapter(optimizer, seed=0, warmup_epochs=0, model=model, keep_best=True)

    def train_step():
        optimizer.zero_grad()
        model(torch.ones(4, 2)).sum().backward()
        optimizer.step()

    train_step()
    tuner.on_epoch_end(metric=-0.5)                            # best so far: kept
    best = {k: v.clone() for k, v in model.state_dict().items()}
    train_step()
    tuner.on_epoch_end(metric=-0.9)                            # worse: not kept
    assert not torch.equal(model.weight, best["weight"])

    tuner.on_epoch_end(metric=float("nan"))                    # diverged: weights restored
    assert all(torch.equal(v, best[k]) for k, v in model.state_dict().items())
    assert tuner.best_metric == -0.5 and tuner.last_rollback
    # The hyperparameters are the rollback's, not those saved with the snapshot.
    assert optimizer.param_groups[0]["lr"] == tuner.history[-1]["next"]["lr"]


def test_small_late_losses_varying_by_large_ratios_are_not_spikes():
    """The ablation's bug: on MNIST the guard read 0.02 -> 0.08 as a spike and cut lr to ~1e-82."""
    _, optimizer, tuner = _setup(spike_factor=3)
    for loss in [2.3] * 10 + [0.02] * 20 + [0.08, 0.1, 0.02, 0.15] * 50:
        tuner.on_batch_end(loss)
    assert tuner.batch_cuts == 0 and optimizer.param_groups[0]["lr"] == 0.1
    assert tuner.on_batch_end(3.0) is True                   # above where training started: a real spike


def test_cuts_stop_at_the_bottom_of_the_search_range():
    _, optimizer, tuner = _setup(spike_factor=3)
    low = tuner.autotune_optimizer.param_space.space["lr"][0]
    cuts = sum(tuner.on_batch_end(float("nan")) for _ in range(50))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(low)
    assert cuts == 7                                         # six halvings from 0.1, then one clamped to 0.001
