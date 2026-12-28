"""Read a go2d log into numpy, or print a summary: python tools/read_log.py LOG

from read_log import read_log
policy, log = read_log("logs/2027-01-05_14-00-00.log")
log["q"]  # one row per motor cycle, one column per joint
steps = log[np.diff(log["policy_steps"], prepend=0) > 0]  # one row per policy step
"""

import json
import sys

import numpy as np

MODES = ["damp", "stand", "sit", "walk", "halt"]


def read_log(path):
    with open(path, "rb") as file:
        header = json.loads(file.readline())
        columns = [
            (name, kind) if count == 1 else (name, kind, count)
            for name, kind, count in header["columns"]
        ]
        return header["policy"], np.fromfile(file, np.dtype(columns))


def summarize(path):
    policy, log = read_log(path)
    seconds = log["seconds"]
    print(f"policy: {policy or 'none'}")
    print(f"{len(log)} rows, {seconds[-1] - seconds[0]:.1f} s")
    print(f"longest time between rows: {np.diff(seconds).max() * 1000:.1f} ms")
    changes = np.flatnonzero(np.diff(log["mode"], prepend=255))
    for row in changes:
        print(f"{seconds[row]:8.1f} s  {MODES[log['mode'][row]]}")
    if policy:
        walking = log[log["mode"] == MODES.index("walk")]
        if len(walking):
            print(
                f"slowest policy step: {walking['policy_micros'].max() / 1000:.2f} ms"
            )


if __name__ == "__main__":
    summarize(sys.argv[1])
