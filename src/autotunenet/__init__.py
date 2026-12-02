"""AutoTuneNet: online hyperparameter adaptation for PyTorch training runs.

    from autotunenet import PyTorchHyperParameterAdapter
    tuner = PyTorchHyperParameterAdapter(optimizer)     # tunes lr around its current value
    ...
    tuner.on_epoch_end(metric=-val_loss)
"""
from importlib import import_module

# Imported on first use, so `autotunenet --help` does not load PyTorch.
_EXPORTS = {
    "PyTorchHyperParameterAdapter": "autotunenet.adapters.pytorch.adapter",
    "infer_space": "autotunenet.adapters.pytorch.adapter",
    "BayesianOptimizer": "autotunenet.bayesian_optimizer",
    "ParameterSpace": "autotunenet.parameters",
    "build_pytorch_autotunenet": "autotunenet.factory",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'autotunenet' has no attribute {name!r}")
