"""The `autotunenet` command: help text, plugins, resumable runs."""
import pytest

from autotunenet import cli
from autotunenet.bench.core.result import RunResult

PLUGIN = '''
from dataclasses import replace
from autotunenet.bench.core.registry import TASKS
TASKS.add("my_blobs", replace(TASKS.get("toy"), name="my_blobs"))
'''

EXPERIMENT = '''
name: mine
epochs: 4
seeds: [1]
tasks: [my_blobs]
scenarios:
  stationary: {}
methods:
  fixed_lr: {}
  pbt: {population: 2, perturbation_interval: 2}
'''


def test_top_level_help_lists_every_command_on_one_line(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    out = capsys.readouterr().out
    for name, (_summary, _, _) in cli.COMMANDS.items():
        assert name in out
    assert "autotunenet <command> --help" in out


@pytest.mark.parametrize("command", list(cli.COMMANDS))
def test_each_command_explains_itself_with_examples(command, capsys):
    with pytest.raises(SystemExit):
        cli.main([command, "--help"])
    out = capsys.readouterr().out
    assert "examples:" in out and f"autotunenet {command}" in out


def test_unknown_experiment_names_the_built_in_ones(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["status", "--experiment", "no_such_experiment"])
    assert "comparison" in str(e.value) + capsys.readouterr().out


def test_a_plugin_task_runs_everywhere_including_ray_workers(tmp_path, capsys):
    plugin, exp = tmp_path / "my_tasks.py", tmp_path / "mine.yaml"
    plugin.write_text(PLUGIN)
    exp.write_text(EXPERIMENT)
    args = ["--experiment", str(exp), "--plugins", str(plugin), "--results-dir", str(tmp_path / "out")]
    assert cli.main(["run", *args, "--device", "cpu", "--no-report"]) == 0
    r = RunResult.load(tmp_path / "out" / "mine" / "pbt" / "my_blobs" / "stationary" / "seed_1.json")
    assert r.task == "my_blobs" and len(r.history) == 4

    capsys.readouterr()
    assert cli.main(["status", *args]) == 0
    assert "mine: 2/2 cells done" in capsys.readouterr().out


SLOW_PLUGIN = '''
import time
from autotunenet.bench.core.method import Method
from autotunenet.bench.core.registry import METHODS

@METHODS.register("sleepy")
class Sleepy(Method):
    def run(self, ctx, ledger):
        time.sleep(30)
'''


def test_run_timeout_fails_a_slow_run_and_moves_on(tmp_path, capsys, monkeypatch):
    from autotunenet.bench.core.registry import METHODS
    from autotunenet.bench.run import TIMEOUT_ENV
    monkeypatch.setattr(METHODS, "_items", dict(METHODS._items))   # the plugin's method stays in this test
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    plugin, exp = tmp_path / "slow.py", tmp_path / "slow.yaml"
    plugin.write_text(SLOW_PLUGIN)
    exp.write_text("name: slow\nepochs: 2\nseeds: [1]\ntasks: [toy]\nscenarios:\n  stationary: {}\n"
                   "methods:\n  sleepy: {}\n  fixed_lr: {}\n")
    code = cli.main(["run", "--experiment", str(exp), "--plugins", str(plugin), "--results-dir",
                     str(tmp_path / "out"), "--device", "cpu", "--no-report", "--run-timeout", "0.02"])
    out = capsys.readouterr().out
    assert TIMEOUT_ENV not in __import__("os").environ                 # does not leak into later runs
    assert code == 1
    assert "✗ sleepy · toy · stationary · seed 1" in out and "run time limit" in out
    assert "✓ fixed_lr · toy · stationary · seed 1" in out          # the next run still ran


def test_fresh_runs_the_selected_cells_again(tmp_path, capsys):
    args = ["run", "-e", "smoke", "--method", "fixed_lr", "--scenario", "stationary",
            "--results-dir", str(tmp_path), "--device", "cpu", "--no-report"]
    assert cli.main(args) == 0
    results = sorted((tmp_path / "smoke" / "fixed_lr").rglob("seed_*.json"))
    assert results
    first = {p: p.stat().st_mtime_ns for p in results}
    capsys.readouterr()

    assert cli.main(args) == 0                                     # without --fresh: nothing to do
    assert "deleted" not in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in results} == first

    assert cli.main([*args, "--fresh"]) == 0
    assert f"deleted {len(results)} earlier result(s)" in capsys.readouterr().out
    assert all(p.stat().st_mtime_ns != first[p] for p in results)
