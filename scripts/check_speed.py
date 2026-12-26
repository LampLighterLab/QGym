"""Compare a commit's simulation speed with the point where it left main.

By default, one Warp pair that only catches large slowdowns, for the pre-push
hook. --full runs the five-pair gate required before merging. Both versions are
measured by the candidate's scripts/.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

from scripts.benchmark_simulation import compare_pairs

ROOT = Path(__file__).resolve().parents[1]
QUICK_THRESHOLD = 0.15
FULL_THRESHOLD = 0.05
FULL_PAIRS = 5
DESKTOP_APP_MIB = 400


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def why_gpu_is_unusable():
    if importlib.util.find_spec("mujoco_warp") is None:
        return "the gpu extra is not installed"
    if shutil.which("nvidia-smi") is None:
        return "there is no NVIDIA GPU"
    query = ["nvidia-smi", "--query-compute-apps=name,used_memory"]
    processes = subprocess.run(
        [*query, "--format=csv,noheader,nounits"], capture_output=True, text=True
    )
    if processes.returncode:
        return "the NVIDIA driver is not working"
    for process in processes.stdout.splitlines():
        name, mib = process.rsplit(", ", 1)
        if mib.isdigit() and int(mib) > DESKTOP_APP_MIB:
            return f"{name} is using the GPU"
    return None


def check_out(commit, scripts_commit, tree):
    git("clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(tree))
    git("checkout", "--quiet", "--detach", commit, cwd=tree)
    git("checkout", "--quiet", scripts_commit, "--", "scripts", cwd=tree)
    return tree


def measure(tree, task, backend):
    output = tree / "speed.json"
    command = [sys.executable, "-P", "-m", "scripts.benchmark_simulation", "run"]
    process = subprocess.run(
        [*command, "--task", task, "--backend", backend, "--output", str(output)],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": str(tree)},
        capture_output=True,
        text=True,
    )
    if process.returncode:
        if tree.name == "reference":
            raise ValueError(f"main cannot run it: {process.stderr.splitlines()[-1]}")
        sys.exit(f"The benchmark failed:\n{process.stderr[-3000:]}")
    return json.loads(output.read_text())


def measure_pairs(reference, candidate, task, backend, pairs):
    with tempfile.TemporaryDirectory(prefix="q2_speed_") as directory:
        trees = [
            check_out(commit, candidate, Path(directory) / name)
            for name, commit in (("reference", reference), ("candidate", candidate))
        ]
        if backend == "vsim":
            for tree in trees:
                vendor = Path("thirdparty", "vlearn")
                (tree / vendor).symlink_to(ROOT / vendor)
        results = [
            [measure(tree, task, backend) for tree in trees] for _ in range(pairs)
        ]
    return zip(*results)


def ms_per_step(results):
    return statistics.median(
        1e3 * result["median_s"] / result["protocol"]["steps"] for result in results
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--backend", choices=("warp", "vsim"), default="warp")
    parser.add_argument("--task", choices=("go2trot", "pendulum"), default="go2trot")
    args = parser.parse_args(argv)

    def finish_unmeasured(reason):
        message = f"Speed NOT checked: {reason}."
        if args.full:
            sys.exit(message)
        print(message)

    for name in [name for name in os.environ if name.startswith("GIT_")]:
        del os.environ[name]
    candidate = git("rev-parse", os.environ.get("PRE_COMMIT_TO_REF", "HEAD"))
    reference = git("merge-base", "origin/main", candidate)
    if reference == candidate:
        return finish_unmeasured("this commit is already on main")
    if reason := why_gpu_is_unusable():
        return finish_unmeasured(reason)

    pairs = FULL_PAIRS if args.full else 1
    threshold = FULL_THRESHOLD if args.full else QUICK_THRESHOLD
    try:
        references, candidates = measure_pairs(
            reference, candidate, args.task, args.backend, pairs
        )
        comparison = compare_pairs(references, candidates, threshold)
    except ValueError as error:
        return finish_unmeasured(f"the versions cannot be compared ({error})")

    ratio = comparison["median_ratio"]
    print(
        f"{args.task} on {args.backend}, {pairs} pair(s): "
        f"{ms_per_step(references):.2f} ms per step at {reference[:8]}, "
        f"{ms_per_step(candidates):.2f} ms at {candidate[:8]} "
        f"({ratio - 1:+.1%} time, limit {threshold:+.0%})"
    )
    if args.full:
        low, high = comparison["interval_95"]
        print(f"95% interval {low - 1:+.1%} to {high - 1:+.1%}: {comparison['status']}")
        sys.exit(comparison["status"] != "pass")
    if ratio > 1 + threshold:
        sys.exit("Confirm with --full. To push anyway: SKIP=speed git push")


if __name__ == "__main__":
    main()
