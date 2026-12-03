"""Experiment files: which methods, tasks, scenarios and seeds to run."""
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from autotunenet.bench.core.registry import METHODS, SCENARIOS, TASKS

BUILT_IN = Path(__file__).resolve().parent.parent / "experiments"


def resolve_experiment(spec) -> Path:
    """An experiment file path, or the name of a built-in one (comparison, smoke, pilot)."""
    path = Path(spec)
    if path.exists():
        return path
    built_in = BUILT_IN / f"{spec}.yaml"
    if built_in.exists():
        return built_in
    names = ", ".join(sorted(p.stem for p in BUILT_IN.glob("*.yaml")))
    raise SystemExit(f"No experiment file '{spec}' and no built-in experiment of that name ({names}).")


@dataclass(frozen=True, order=True)
class Cell:
    """One run: a method on a task under a scenario with a seed."""
    task: str
    scenario: str
    method: str
    seed: int

    def label(self) -> str:
        return f"{self.method} · {self.task} · {self.scenario} · seed {self.seed}"

    def to_dict(self) -> dict:
        return {"task": self.task, "scenario": self.scenario, "method": self.method, "seed": self.seed}


@dataclass
class Experiment:
    """
    Example (the built-in comparison.yaml):

        name: comparison
        epochs: 10
        seeds: [42, 43, 44]
        tasks: [mnist, cifar10]
        scenarios:
          stationary: {}
          gradient_noise: {start_epoch: 5, std: 0.02, tasks: [mnist]}  # `tasks` limits a scenario
          bad_initial_lr: {initial_lr: 0.1, methods: [fixed_lr]}       # and so does `methods`
        methods:
          fixed_lr: {}
          autotunenet: {n_startup_trials: 3}                            # constructor arguments
    """
    name: str
    epochs: int
    seeds: list[int]
    tasks: list[str]
    scenarios: dict[str, dict]
    methods: dict[str, dict]

    @classmethod
    def load(cls, path) -> "Experiment":
        path = resolve_experiment(path)
        with open(path) as f:
            raw = yaml.safe_load(f)
        exp = cls(
            name=raw["name"],
            epochs=int(raw["epochs"]),
            seeds=[int(s) for s in raw["seeds"]],
            tasks=list(raw["tasks"]),
            scenarios={k: dict(v or {}) for k, v in raw["scenarios"].items()},
            methods={k: dict(v or {}) for k, v in raw["methods"].items()},
        )
        exp.validate()
        return exp

    def validate(self) -> None:
        for name in self.tasks:
            TASKS.get(name)
        for name, params in self.scenarios.items():
            SCENARIOS.get(params.get("uses", name))
            for task in params.get("tasks", []):
                TASKS.get(task)
            for method in params.get("methods", []):
                if method not in self.methods:
                    raise KeyError(f"Scenario '{name}' lists method '{method}', which this experiment does not run")
        for name, params in self.methods.items():
            METHODS.get(params.get("uses", name))

    def scenario_params(self, name: str) -> dict:
        return {k: v for k, v in self.scenarios[name].items() if k not in ("tasks", "methods", "uses")}

    def scenario_class(self, name: str) -> str:
        """The registered scenario behind `name`; a variant (`uses: <scenario>`) names it."""
        return self.scenarios[name].get("uses", name)

    def build_method(self, name: str):
        """The method `name`; a variant (`uses: <method>` plus its own arguments) builds the method it uses."""
        params = dict(self.methods[name])
        return METHODS.get(params.pop("uses", name))(**params)

    def cells(self, methods: Sequence[str] | None = None, tasks: Sequence[str] | None = None,
              scenarios: Sequence[str] | None = None) -> list[Cell]:
        out = []
        for task in self.tasks:
            for scenario, params in self.scenarios.items():
                if "tasks" in params and task not in params["tasks"]:
                    continue
                for method in self.methods:
                    if "methods" in params and method not in params["methods"]:
                        continue
                    for seed in self.seeds:
                        cell = Cell(task, scenario, method, seed)
                        if methods and method not in methods:
                            continue
                        if tasks and task not in tasks:
                            continue
                        if scenarios and scenario not in scenarios:
                            continue
                        out.append(cell)
        return sorted(out)


def parse_shard(spec: str):
    """'2/4' -> (2, 4). Shards are 1-based."""
    try:
        index, count = (int(x) for x in spec.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like 2/4, got '{spec}'") from None
    if not 1 <= index <= count:
        raise ValueError(f"--shard index must be between 1 and {count}, got {index}")
    return index, count


def take_shard(cells: list[Cell], index: int, count: int) -> list[Cell]:
    """Round-robin split, so each shard gets a similar mix of tasks and methods."""
    return cells[index - 1::count]
