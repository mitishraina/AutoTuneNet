"""The Kaggle runtime end to end against a fake `kaggle` CLI: no network, no account, no waiting.

The fake records what is pushed, reports each notebook's state from a script, and serves the
output archive a real notebook would leave: results/<experiment>/... and logs/gpu<N>.log.
"""
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from autotunenet.bench.core.experiment import Experiment, resolve_experiment
from autotunenet.bench.progress import MARKER
from autotunenet.bench.run import path_of, pending_cells
from autotunenet.bench.runtimes import kaggle as K


def _job(notebook: Path) -> dict:
    """The JOB a generated notebook runs (the same way test_cloud reads it)."""
    nb = json.loads(notebook.read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    ns: dict = {}
    exec(code.split("WORK =")[0], ns)
    return ns["JOB"]


class FakeKaggle:
    """Stands in for `autotunenet.bench.runtimes.kaggle.kaggle(...)`.

    `states[slug]` is the list of states `kernels status` reports in turn (the last one
    repeats); `fail` holds `tuple(cell.to_dict().values())` of cells the notebook does not finish.
    """

    def __init__(self, exp: Experiment, states: dict | None = None, fail: set | None = None):
        self.exp, self.states, self.fail = exp, states or {}, fail or set()
        self.pushed: dict[str, dict] = {}          # notebook id -> {"meta":..., "job":...}
        self.calls: list[tuple] = []

    def __call__(self, *args, check=True, capture=False):
        self.calls.append(args)
        out = SimpleNamespace(stdout="", stderr="", returncode=0)
        if args[:2] == ("config", "view"):
            out.stdout = "username: someone\n"
        elif args[:2] == ("kernels", "push"):
            folder = Path(args[args.index("-p") + 1])
            meta = json.loads((folder / "kernel-metadata.json").read_text())
            self.pushed[meta["id"]] = {"meta": meta, "job": _job(folder / "run.ipynb")}
        elif args[:2] == ("kernels", "status"):
            slug = args[2].split("/")[1]
            script = self.states.setdefault(slug, ["complete"])
            state = script.pop(0) if len(script) > 1 else script[0]
            out.stdout = f'{args[2]} has status "KernelWorkerStatus.{state.upper()}"'
        elif args[:2] == ("kernels", "output"):
            self._write_output(args[2], Path(args[args.index("-p") + 1]))
        return out

    def _write_output(self, kernel_id: str, dest: Path):
        job = self.pushed[kernel_id]["job"]
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            def add(name: str, text: str):
                data = text.encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            for gpu, cells in enumerate(job["gpu_cells"]):
                log = []
                for i, c in enumerate(cells, 1):
                    key = tuple(c.values())
                    if key in self.fail:
                        log.append(MARKER + json.dumps({"event": "failed", "i": i, "n": len(cells), **c,
                                                        "error": "boom", "time": 0}))
                        continue
                    cell = next(x for x in self.exp.cells() if x.to_dict() == c)
                    rel = path_of(Path("results"), self.exp, cell)
                    add(str(rel), json.dumps({"metrics": {"test_accuracy": 0.9}}))
                    log.append(MARKER + json.dumps({"event": "done", "i": i, "n": len(cells), **c,
                                                    "accuracy": 0.9, "seconds": 1, "time": 0}))
                add(f"logs/gpu{gpu}.log", "\n".join(log) + "\n")
        (dest / "autotunenet_results.tar.gz").write_bytes(buf.getvalue())


class FakeClock:
    """time.time/time.sleep for the follow loop: sleeping advances the clock instantly."""

    def __init__(self):
        self.now = 1_000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class NoFollower:
    """LogFollower without `kaggle kernels logs -f`."""
    started: list = []

    def __init__(self, slug, kernel_id, log_file, events):
        self.slug = slug

    def start(self):
        NoFollower.started.append(self.slug)

    def stop(self):
        pass


@pytest.fixture
def smoke(tmp_path, monkeypatch):
    exp = Experiment.load("smoke")

    def install(**kwargs):
        fake = FakeKaggle(exp, **kwargs)
        monkeypatch.setattr(K, "kaggle", fake)
        monkeypatch.setattr(K, "time", FakeClock())
        monkeypatch.setattr(K, "LogFollower", NoFollower)
        monkeypatch.setattr(K, "install_spec", lambda: "autotunenet[bench]==0.0.0")
        NoFollower.started = []
        return fake

    return exp, tmp_path, install


def _run(exp, results_dir, parallel=2):
    return K.Kaggle().run(exp, resolve_experiment("smoke"), exp.cells(), results_dir, [], parallel, "auto")


def test_a_round_pushes_private_gpu_notebooks_and_downloads_every_result(smoke, capsys):
    exp, results_dir, install = smoke
    fake = install(states={"autotunenet-smoke-1-of-2": ["queued", "running", "complete"],
                           "autotunenet-smoke-2-of-2": ["running", "complete"]})

    left = _run(exp, results_dir)

    assert left == []
    assert all(path_of(results_dir, exp, c).exists() for c in exp.cells())
    assert len(fake.pushed) == 2
    for pushed in fake.pushed.values():
        meta = pushed["meta"]
        assert meta["is_private"] and meta["enable_gpu"] and meta["code_file"] == "run.ipynb"
        assert pushed["job"]["install"] == "autotunenet[bench]==0.0.0"
    pushed_cells = [tuple(c.values()) for p in fake.pushed.values() for g in p["job"]["gpu_cells"] for c in g]
    assert sorted(pushed_cells) == sorted(tuple(c.to_dict().values()) for c in exp.cells())
    # Logs are streamed only while a notebook runs; its GPU logs are kept after download.
    assert sorted(NoFollower.started) == ["autotunenet-smoke-1-of-2", "autotunenet-smoke-2-of-2"]
    assert (results_dir / "smoke" / ".runtime" / "logs" / "autotunenet-smoke-1-of-2" / "gpu0.log").exists()
    state = json.loads((results_dir / "smoke" / ".runtime" / "kaggle.json").read_text())
    assert all(nb["pushed"] and nb["pulled"] and nb["state"] == "complete" for nb in state["notebooks"])
    out = capsys.readouterr().out
    assert f"finished {len(exp.cells())}/{len(exp.cells())}" in out


def test_failed_runs_are_left_pending_and_the_next_run_retries_only_them(smoke):
    exp, results_dir, install = smoke
    failing = exp.cells()[0]
    install(fail={tuple(failing.to_dict().values())},
            states={"autotunenet-smoke-1-of-2": ["error"], "autotunenet-smoke-2-of-2": ["complete"]})

    left = _run(exp, results_dir)
    assert [c.to_dict() for c in left] == [failing.to_dict()]

    fake = install()                                   # the next command: a new round for what is left
    assert _run(exp, results_dir) == []
    assert len(fake.pushed) == 1
    (only,) = fake.pushed.values()
    assert [c for g in only["job"]["gpu_cells"] for c in g] == [failing.to_dict()]
    state = json.loads((results_dir / "smoke" / ".runtime" / "kaggle.json").read_text())
    assert state["round"] == 2


def test_running_again_while_a_round_runs_does_not_push_it_twice(smoke):
    exp, results_dir, install = smoke
    fake = install()
    runtime = K.Kaggle()
    runtime.prepare(exp, resolve_experiment("smoke"), exp.cells(), results_dir, [], 2)
    runtime.start(exp, results_dir)
    assert len(fake.pushed) == 2

    fake.states = {nb: ["running"] for nb in ("autotunenet-smoke-1-of-2", "autotunenet-smoke-2-of-2")}
    runtime.prepare(exp, resolve_experiment("smoke"), exp.cells(), results_dir, [], 2)   # keeps the round
    runtime.start(exp, results_dir)
    assert sum(1 for call in fake.calls if call[:2] == ("kernels", "push")) == 2
    assert pending_cells(exp, results_dir) == exp.cells()
