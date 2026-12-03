from autotunenet.bench.core.registry import SCENARIOS
from autotunenet.bench.scenarios.base import Scenario


@SCENARIOS.register("bad_initial_lr")
class BadInitialLR(Scenario):
    """
    Every method starts from a deliberately bad learning rate (stress test).

    Give either an absolute `initial_lr`, or `lr_factor`: a multiple of the
    task's own learning rate, so the test is equally hard on every task
    (MNIST trains at 0.01, CIFAR-10 at 0.001).
    """
    overrides_initial_lr = True

    def __init__(self, initial_lr: float | None = None, lr_factor: float | None = None):
        if (initial_lr is None) == (lr_factor is None):
            raise ValueError("bad_initial_lr takes exactly one of initial_lr and lr_factor")
        self._initial_lr = initial_lr
        self._lr_factor = lr_factor

    def initial_lr(self, task) -> float:
        return self._initial_lr if self._initial_lr is not None else task.lr * self._lr_factor
