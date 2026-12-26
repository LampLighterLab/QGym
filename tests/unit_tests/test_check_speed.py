"""The speed check must measure the right commits and never pass unmeasured."""

import subprocess
from types import SimpleNamespace

import pytest

from scripts import check_speed
from tests.unit_tests.test_benchmark_simulation import result


@pytest.fixture
def slowdown(monkeypatch):
    def set_slowdown(ratio):
        def measure_pairs(reference, candidate, task, backend, pairs):
            return [result(1.0)] * pairs, [result(ratio)] * pairs

        monkeypatch.setattr(check_speed, "measure_pairs", measure_pairs)

    commits = {"rev-parse": "candidate", "merge-base": "reference"}
    monkeypatch.setattr(check_speed, "git", lambda command, *_: commits[command])
    monkeypatch.setattr(check_speed, "why_gpu_is_unusable", lambda: None)
    return set_slowdown


def test_quick_check_rejects_only_large_slowdowns(slowdown):
    slowdown(1.10)
    check_speed.main([])
    slowdown(1.20)
    with pytest.raises(SystemExit, match="Confirm with --full"):
        check_speed.main([])


@pytest.mark.parametrize("ratio, exit_code", [(1.02, 0), (1.10, 1)])
def test_full_check_enforces_the_merge_limit(slowdown, ratio, exit_code):
    slowdown(ratio)
    with pytest.raises(SystemExit) as stopped:
        check_speed.main(["--full"])
    assert stopped.value.code == exit_code


def test_busy_gpu_lets_a_push_through_but_fails_the_full_check(
    slowdown, monkeypatch, capsys
):
    slowdown(1.0)
    monkeypatch.setattr(check_speed, "why_gpu_is_unusable", lambda: "training")
    check_speed.main([])
    assert "NOT checked: training" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="NOT checked: training"):
        check_speed.main(["--full"])


def test_reference_runs_its_own_code_under_the_candidates_benchmark(
    tmp_path, monkeypatch
):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(check_speed, "ROOT", repo)

    def git(*args):
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        return subprocess.check_output(["git", *identity, *args], cwd=repo, text=True)

    def commit(version):
        for name in ("gym", "scripts"):
            (repo / name).mkdir(exist_ok=True)
            (repo / name / "code.py").write_text(version)
        git("add", ".")
        git("commit", "--quiet", "--message", version)
        return git("rev-parse", "HEAD").strip()

    git("init", "--quiet")
    old, new = commit("old"), commit("new")
    (repo / "gym" / "code.py").write_text("uncommitted")

    reference = check_speed.check_out(old, new, tmp_path / "reference")
    candidate = check_speed.check_out(new, new, tmp_path / "candidate")

    assert (reference / "gym" / "code.py").read_text() == "old"
    assert (candidate / "gym" / "code.py").read_text() == "new"
    assert (reference / "scripts" / "code.py").read_text() == "new"


@pytest.mark.parametrize("version, blocks", [("reference", False), ("candidate", True)])
def test_only_a_failure_of_the_new_version_blocks_a_push(
    monkeypatch, tmp_path, version, blocks
):
    failed = SimpleNamespace(returncode=1, stderr="Traceback\nImportError: BACKENDS")
    monkeypatch.setattr(check_speed.subprocess, "run", lambda *a, **k: failed)

    with pytest.raises(SystemExit if blocks else ValueError, match="ImportError"):
        check_speed.measure(tmp_path / version, "go2trot", "warp")
