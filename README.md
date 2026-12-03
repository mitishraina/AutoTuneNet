<div align="center">

# AutoTuneNet: Online Hyperparameter Adaptation

Bayesian hyperparameter tuning *during* a single PyTorch training run, with bounded updates and rollback.

[![CI](https://github.com/mitishraina/AutoTuneNet/actions/workflows/ci.yml/badge.svg)](https://github.com/mitishraina/AutoTuneNet/actions/workflows/ci.yml)
[![Docs](https://github.com/mitishraina/AutoTuneNet/actions/workflows/docs.yml/badge.svg)](https://mitishraina.github.io/AutoTuneNet/)
[![PyPI](https://img.shields.io/pypi/v/autotunenet.svg)](https://pypi.org/project/autotunenet/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/mitishraina/AutoTuneNet/blob/main/LICENSE)

[Documentation](https://mitishraina.github.io/AutoTuneNet/) · [Quick start](https://mitishraina.github.io/AutoTuneNet/quickstart/) · [API reference](https://mitishraina.github.io/AutoTuneNet/api/) · [Benchmarks](https://mitishraina.github.io/AutoTuneNet/benchmarks/) · [Citation](#citation)

</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/mitishraina/AutoTuneNet/main/docs/assets/architecture.svg" width="100%" alt="AutoTuneNet architecture: the training run sends a validation metric to the controller, which smooths it, checks stability, and either updates a TPE surrogate and applies a bounded hyperparameter change, or rolls back to the last stable configuration." />
</p>

## Abstract

Hyperparameters such as the learning rate are usually fixed before training or follow a predefined schedule, but the best values change during a run, and long jobs are expensive to restart. AutoTuneNet treats tuning as an online control problem inside one run. At each tuning step, a Bayesian optimizer (Optuna TPE, ask–tell) scores the configuration that just ran and proposes the next one. The proposal is applied with a bounded change. A stability monitor rolls back to the last good configuration when the smoothed validation score regresses repeatedly. It attaches to an existing PyTorch loop with one call per epoch. The repository also contains a benchmark harness that compares this against schedules, offline HPO (Optuna, ASHA, Hyperband) and population-based training under controlled shifts, with the compute of every method recorded.

## How it works

Each time you call `adapter.on_epoch_end(metric)`, AutoTuneNet does four things:

1. **Score** the hyperparameters that ran during the last epoch, using your validation metric (e.g. `-val_loss`).
2. **Check stability.** It compares the smoothed score with the best so far. With the defaults, if the score has dropped more than 20% for 2 epochs in a row, it **rolls back** to the last hyperparameters that worked and waits a few epochs before judging again.
3. **Propose** the next hyperparameters with Bayesian optimisation (Optuna TPE), which learns from every epoch scored so far.
4. **Apply them in small steps.** Each value can move by at most ±`max_delta` per epoch (with `max_delta=0.5`, a learning rate of 0.01 can only move to between 0.005 and 0.015), so training never jumps to an extreme setting.

| | Offline HPO | LR schedules | PBT | **AutoTuneNet** |
|---|---|---|---|---|
| Training runs | many | one | several in parallel | **one** |
| Reacts to metrics | between trials | no | yes | **yes, every step** |
| Safety | — | — | — | **bounded steps, rollback, cooldown** |

The full control loop, its guarantees and its limits: [How it works](https://mitishraina.github.io/AutoTuneNet/concepts/).

## Installation

```bash
pip install autotunenet                 # library + `autotunenet` command
pip install "autotunenet[bench]"        # + PBT (Ray Tune), Kaggle runtime, report figures
```

Requires Python 3.10+ and PyTorch. For development: `git clone`, then `uv sync` ([details](https://mitishraina.github.io/AutoTuneNet/installation/)).

## Quick start

```python
import torch
from autotunenet import PyTorchHyperParameterAdapter

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
tuner = PyTorchHyperParameterAdapter(optimizer)  # tunes lr in [1e-4, 0.1] around its start

for epoch in range(epochs):
    train_one_epoch(model, optimizer)
    val_loss = evaluate(model)
    tuner.on_epoch_end(metric=-val_loss)        # higher is better; sets the next epoch's lr
```

A complete script that runs in a second: [`examples/quickstart.py`](https://github.com/mitishraina/AutoTuneNet/blob/main/examples/quickstart.py). Choosing ranges, several parameters, YAML configs, param groups, schedulers and checkpoints are covered in the [user guide](https://mitishraina.github.io/AutoTuneNet/configuration/).

## Benchmarks

<p align="center">
  <img src="https://raw.githubusercontent.com/mitishraina/AutoTuneNet/main/benchmarks/results/comparison/report/support_matrix.svg" width="100%" alt="Support matrix: test accuracy of AutoTuneNet and seven other learning-rate strategies on MNIST and CIFAR-10 across four scenarios, coloured by the difference from a fixed learning rate" />
</p>

Test accuracy on the held-out split, as mean ± std over 3 seeds (42–44), from runs on Kaggle T4 GPUs; the notebooks that ran them are in [`benchmarks/results/comparison/notebooks/`](https://github.com/mitishraina/AutoTuneNet/tree/main/benchmarks/results/comparison/notebooks/). Each cell is coloured by its difference from Fixed LR (the top row), and the last column shows each method's training cost. All tables and figures: [Results](https://mitishraina.github.io/AutoTuneNet/benchmarks/results/).

**What the results show.** AutoTuneNet does not beat a cosine schedule or ReduceLROnPlateau on accuracy in these benchmarks, and when training starts with a learning rate that is too high it decays it too far ([recovery results](https://mitishraina.github.io/AutoTuneNet/benchmarks/results/#recovery-a-learning-rate-3-and-10-too-high)). Use it when you want online tuning within one run with bounded, logged, reversible decisions, not as a way to gain accuracy over a good schedule.

Reproduce or extend:

```bash
autotunenet run --experiment comparison                       # on this machine
autotunenet run --experiment comparison --runtime kaggle      # on Kaggle GPUs, with your account
autotunenet run --experiment mine.yaml --plugins my_tasks.py  # your own dataset, model or scenario
```

Every command can be stopped and rerun; only unfinished runs train. `autotunenet --help` lists the commands. See the [benchmark guide](https://mitishraina.github.io/AutoTuneNet/benchmarks/).

## Documentation

| | |
|---|---|
| [Installation](https://mitishraina.github.io/AutoTuneNet/installation/) · [Quick start](https://mitishraina.github.io/AutoTuneNet/quickstart/) | Getting it running |
| [How it works](https://mitishraina.github.io/AutoTuneNet/concepts/) · [Configuration](https://mitishraina.github.io/AutoTuneNet/configuration/) · [PyTorch guide](https://mitishraina.github.io/AutoTuneNet/pytorch/) | Using it well |
| [Problem definition (OHA)](https://mitishraina.github.io/AutoTuneNet/oha/) | The formal setting |
| [Benchmarks](https://mitishraina.github.io/AutoTuneNet/benchmarks/) · [CLI](https://mitishraina.github.io/AutoTuneNet/benchmarks/cli/) · [Runtimes](https://mitishraina.github.io/AutoTuneNet/benchmarks/runtimes/) · [Extending](https://mitishraina.github.io/AutoTuneNet/benchmarks/extending/) | Comparing methods |
| [API reference](https://mitishraina.github.io/AutoTuneNet/api/) · [FAQ](https://mitishraina.github.io/AutoTuneNet/faq/) | Lookup |

The same pages are in [`docs/`](https://github.com/mitishraina/AutoTuneNet/tree/main/docs/) for reading on GitHub.

Known limitations and the work planned for each are tracked in [issue #58](https://github.com/mitishraina/AutoTuneNet/issues/58).

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](https://github.com/mitishraina/AutoTuneNet/blob/main/CONTRIBUTING.md), the [Code of Conduct](https://github.com/mitishraina/AutoTuneNet/blob/main/CODE_OF_CONDUCT.md), the [security policy](https://github.com/mitishraina/AutoTuneNet/blob/main/SECURITY.md) and the [accessibility statement](https://github.com/mitishraina/AutoTuneNet/blob/main/ACCESSIBILITY.md). AutoTuneNet builds on [Optuna](https://optuna.org/) and [PyTorch](https://pytorch.org/), and the PBT baseline uses [Ray Tune](https://docs.ray.io/en/latest/tune/). Released under the [MIT License](https://github.com/mitishraina/AutoTuneNet/blob/main/LICENSE).

## Citation

```bibtex
@software{raina2025autotunenet,
  author    = {Raina, Mitish},
  title     = {{AutoTuneNet}: Online Hyperparameter Adaptation},
  year      = {2025},
  version   = {1.1.0},
  url       = {https://github.com/mitishraina/AutoTuneNet},
  license   = {MIT}
}
```
