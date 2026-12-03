from optuna.trial import TrialState

from autotunenet.bench.core.method import Controller, SingleRunMethod
from autotunenet.bench.core.registry import METHODS
from autotunenet.factory import build_pytorch_autotunenet


class _AutoTuneNet(Controller):
    def __init__(self, adapter, keep_best: bool):
        self.adapter = adapter
        self.keep_best = keep_best
        self.rollbacks = 0
        self.restored_best = False

    def on_train_start(self, model) -> None:
        if self.keep_best:
            self.adapter.model, self.adapter.keep_best = model, True

    def on_batch_end(self, loss: float) -> None:
        self.adapter.on_batch_end(loss)

    def on_epoch_end(self, epoch: int, val_loss: float) -> None:
        self.adapter.on_epoch_end(metric=-val_loss)
        self.rollbacks += int(self.adapter.last_rollback)

    def on_train_end(self) -> None:
        # End at the best epoch rather than the last (standard early-stopping practice).
        if self.keep_best:
            self.restored_best = self.adapter.restore_best()

    def extra(self):
        study = self.adapter.autotune_optimizer.study
        out = {
            "rollbacks": self.rollbacks,
            "configs_scored": sum(t.state == TrialState.COMPLETE for t in study.trials),
            "decisions": [{k: row[k] for k in ("epoch", "action", "reason", "metric", "next")}
                          for row in self.adapter.history],
        }
        if self.adapter.spike_factor is not None:
            out["batch_cuts"] = self.adapter.batch_cuts
        if self.keep_best:
            out["restored_best"] = self.restored_best
            out["best_val_loss"] = -self.adapter.best_metric if self.adapter.best_metric is not None else None
        return out


@METHODS.register("autotunenet")
class AutoTuneNet(SingleRunMethod):
    """
    AutoTuneNet: online Bayesian tuning of the learning rate within one run,
    with stability guard and rollback. The search range is the task's lr_range
    (log scale), shared with every other tuning method, unless `infer_range`
    is set: then it is inferred from the starting learning rate, as a user
    without a hand-set range would get.

    The v1.2 options are off by default, so the published `comparison`
    settings are unchanged: `score="progress"`, `history_window`,
    `spike_factor` (divergence guard per batch) and `keep_best` (end the run
    at its best epoch's weights).
    """

    def __init__(self, n_startup_trials: int = 3, tune_n_steps: int = 1, warmup_epochs: int = 2,
                 max_delta: float = 0.5, smoothing_window: int = 3, max_regression: float = 0.2,
                 patience: int = 2, cooldown: int = 3, score: str = "level", history_window: int | None = None,
                 spike_factor: float | None = None, keep_best: bool = False, infer_range: bool = False):
        self.settings = {
            "search": {"n_startup_trials": n_startup_trials, "history_window": history_window},
            "tuning": {"tune_n_steps": tune_n_steps, "warmup_epochs": warmup_epochs, "max_delta": max_delta,
                       "score": score, "spike_factor": spike_factor},
            "metrics": {"smoothing_window": smoothing_window},
            "stability": {"max_regression": max_regression, "patience": patience, "cooldown": cooldown},
        }
        self.keep_best = keep_best
        self.infer_range = infer_range

    def config_for(self, task, initial_lr: float | None = None) -> dict:
        if self.infer_range and initial_lr is not None:
            from autotunenet.adapters.pytorch.adapter import INFER_ABOVE, INFER_BELOW
            low, high = initial_lr / INFER_BELOW, initial_lr * INFER_ABOVE
        else:
            low, high = task.lr_range
        return {"parameter_space": {"lr": {"low": low, "high": high, "log": True}}, **self.settings}

    def make_controller(self, optimizer, ctx):
        config = self.config_for(ctx.task, optimizer.param_groups[0]["lr"])
        adapter = build_pytorch_autotunenet(optimizer, config, seed=ctx.seed)
        return _AutoTuneNet(adapter, self.keep_best)
