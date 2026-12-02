import json

from autotunenet.bench.core.experiment import BUILT_IN, Experiment
from autotunenet.bench.runtimes import RUNTIMES, get_runtime
from autotunenet.bench.runtimes.kaggle import GPUS_PER_NOTEBOOK, Kaggle, render_notebook, slugify


def test_slugs_are_kaggle_safe():
    assert slugify("autotunenet Comparison 2 of 3") == "autotunenet-comparison-2-of-3"


def test_runtimes_are_registered():
    assert {"machine", "kaggle"} <= set(RUNTIMES)
    assert get_runtime("machine").name == "machine"


def test_notebook_has_readable_steps_and_valid_code():
    job = {"install": "autotunenet[bench]==1.0.2", "experiment": "pilot", "experiment_yaml": "name: pilot\n",
           "plugins": {}, "gpu_cells": [[{"method": "pbt", "task": "mnist", "scenario": "stationary", "seed": 0}], []]}
    nb = render_notebook(job, "autotunenet pilot 1 of 2")
    assert nb["nbformat"] == 4
    kinds = [c["cell_type"] for c in nb["cells"]]
    assert kinds[0] == "markdown" and kinds.count("code") >= 4
    title = "".join(nb["cells"][0]["source"])
    assert "autotunenet pilot 1 of 2" in title and "autotunenet[bench]==1.0.2" in title
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(code, "run.ipynb", "exec")
    namespace = {}
    exec(code.split("WORK =")[0], namespace)
    assert namespace["JOB"] == job


def test_prepare_spreads_every_pending_cell_over_the_gpus_once(tmp_path, monkeypatch):
    monkeypatch.setattr(Kaggle, "user", property(lambda self: "someone"))
    monkeypatch.setattr(Kaggle, "_dataset_exists", lambda self, task: True)
    exp = Experiment.load("smoke")
    from autotunenet.bench.core.experiment import resolve_experiment
    Kaggle().prepare(exp, resolve_experiment("smoke"), exp.cells(), tmp_path, [], parallel=5)   # capped at 2

    state = json.loads((tmp_path / "smoke" / ".runtime" / "kaggle.json").read_text())
    assert state["round"] == 1 and len(state["notebooks"]) <= 2
    assigned = []
    for nb in state["notebooks"]:
        notebook = json.loads((tmp_path / "smoke" / "notebooks" / f"{nb['slug']}.ipynb").read_text())
        code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        ns = {}
        exec(code.split("WORK =")[0], ns)
        assert len(ns["JOB"]["gpu_cells"]) == GPUS_PER_NOTEBOOK
        assigned += [tuple(c.values()) for g in ns["JOB"]["gpu_cells"] for c in g]
    assert sorted(assigned) == sorted(tuple(c.to_dict().values()) for c in exp.cells())


def test_a_deleted_notebook_ends_its_round(tmp_path, monkeypatch):
    """A notebook deleted on Kaggle must not keep `run` waiting forever."""
    from types import SimpleNamespace

    from autotunenet.bench.runtimes import kaggle as K
    exp = Experiment.load("smoke")
    monkeypatch.setattr(K.Kaggle, "user", property(lambda self: "someone"))
    monkeypatch.setattr(K, "kaggle", lambda *a, **k: SimpleNamespace(
        stdout="", stderr="Cannot access kernel 'someone/nb' (Permission 'kernels.get' was denied)."))
    runtime = K.Kaggle()
    runtime._save(exp, tmp_path, {"round": 1, "install": "x", "notebooks": [
        {"id": "someone/nb", "slug": "nb", "title": "t", "datasets": [], "cells": 2,
         "pushed": True, "pulled": False, "state": "running"}]})
    assert runtime._state_of("someone/nb") == "missing"
    assert runtime.pull(exp, tmp_path, quiet=True) == 0
    assert not runtime.in_progress(exp, tmp_path)


def test_prepare_replaces_a_round_whose_notebooks_are_gone(tmp_path, monkeypatch, capsys):
    """`run` after the notebooks were deleted must plan new ones, not 'continue' nothing."""
    from types import SimpleNamespace

    from autotunenet.bench.runtimes import kaggle as K
    exp = Experiment.load("smoke")
    monkeypatch.setattr(K.Kaggle, "user", property(lambda self: "someone"))
    monkeypatch.setattr(K.Kaggle, "_dataset_exists", lambda self, task: False)
    monkeypatch.setattr(K, "kaggle", lambda *a, **k: SimpleNamespace(
        stdout="", stderr="Cannot access kernel 'someone/nb' (Permission 'kernels.get' was denied)."))
    runtime = K.Kaggle()
    runtime._save(exp, tmp_path, {"round": 1, "install": "x", "notebooks": [
        {"id": "someone/nb", "slug": "nb", "title": "t", "datasets": [], "cells": 2,
         "pushed": True, "pulled": False, "state": "running"}]})
    runtime.prepare(exp, BUILT_IN / "smoke.yaml", None, tmp_path, [], 2)
    state = runtime._load(exp, tmp_path)
    assert state["round"] == 2
    assert state["notebooks"] and not any(nb["pushed"] for nb in state["notebooks"])
    assert "still in progress" not in capsys.readouterr().out


def test_dataset_upload_leaves_out_archives_whose_contents_are_uploaded(tmp_path, monkeypatch):
    """Kaggle fails to process a dataset holding both x.gz and x (as torchvision leaves MNIST)."""
    import tarfile

    from autotunenet.bench.runtimes import kaggle as K
    raw = tmp_path / "MNIST" / "raw"
    raw.mkdir(parents=True)
    for name in ("train-images", "train-images.gz", "only-packed.gz"):
        (raw / name).write_text("x")
    monkeypatch.setattr(K, "DATA_DIR", tmp_path)
    with tarfile.open(tmp_path / "data.tar", "w") as tar:
        tar.add(raw, arcname="MNIST/raw", filter=K._skip_unpacked_archives)
    with tarfile.open(tmp_path / "data.tar") as tar:
        names = sorted(n for n in tar.getnames() if n != "MNIST/raw")
    assert names == ["MNIST/raw/only-packed.gz", "MNIST/raw/train-images"]
