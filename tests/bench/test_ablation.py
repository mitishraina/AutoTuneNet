"""The v1.2 AutoTuneNet options run end to end in the harness, as variants of one method."""
import json

import yaml

from autotunenet import cli
from autotunenet.bench.core.experiment import Experiment

VARIANTS = {
    "autotunenet_progress": {"score": "progress"},
    "autotunenet_window": {"history_window": 3},
    "autotunenet_spike": {"spike_factor": 3},
    "autotunenet_best": {"keep_best": True},
    "autotunenet_inferred": {"infer_range": True},
}


def test_every_variant_runs_and_records_its_decisions(tmp_path):
    base = {"n_startup_trials": 1, "warmup_epochs": 1}
    exp = {"name": "ablation_toy", "epochs": 4, "seeds": [0], "tasks": ["toy"],
           "scenarios": {"stationary": {}, "bad_initial_lr": {"initial_lr": 0.5}},
           "methods": {"fixed_lr": {}, "autotunenet": base,
                       **{name: {**base, "uses": "autotunenet", **opts} for name, opts in VARIANTS.items()}}}
    path = tmp_path / "ablation_toy.yaml"
    path.write_text(yaml.safe_dump(exp))
    results = tmp_path / "results"

    assert cli.main(["run", "-e", str(path), "--results-dir", str(results), "--device", "cpu"]) == 0

    loaded = Experiment.load(path)
    assert len(loaded.cells()) == 14
    for name in ["autotunenet", *VARIANTS]:
        result = json.loads((results / "ablation_toy" / name / "toy" / "stationary" / "seed_0.json").read_text())
        extra = result["extra"]
        assert [d["action"] for d in extra["decisions"]][:2] == ["warmup", "start"]
        assert ("batch_cuts" in extra) == (name == "autotunenet_spike")
        assert ("restored_best" in extra) == (name == "autotunenet_best")
    best_path = results / "ablation_toy" / "autotunenet_best" / "toy" / "stationary" / "seed_0.json"
    best = json.loads(best_path.read_text())
    assert best["extra"]["restored_best"] is True
    assert (results / "ablation_toy" / "report" / "support_matrix.md").read_text().count("AutoTuneNet ·") == 5
