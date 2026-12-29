---
name: q2-testing-and-debugging
description: Choose, run, or write Q2 tests, and diagnose install problems, crashes, hangs, wrong physics, stale state, or odd training results. Use before claiming that a change works.
---

# Q2 Testing and Debugging

`AGENTS.md`, "Validation", lists the test commands and the evidence that each kind of
change needs. On the shared workstation, run them through
`python3 scripts/run_resource_limited.py run -- COMMAND`.

## Prove a change

- A skipped Warp or VSim test proves nothing about that backend. Say what ran.
- For a refactor, record observations, states and rewards of every task with the same seed
  before and after, for a few hundred steps, and compare them exactly. Explain every
  difference.
- For physics, test a predicted quantity such as energy, weight or impulse. A good-looking
  gait is not evidence.
- Average contact forces over some steps; a single one can be zero on a robot at rest.
- Check values where they enter: configs, assets and engines. Do not re-check a tensor
  that our own code has just built.

## Find a fault

1. Reproduce it with a fixed task, backend and seed.
2. Name the possible causes and the cheapest observation that separates them.
3. Fix the source, not the symptom. No fallback, no `try/except`.
4. Add a test that fails without the fix, and remove debug code.

| Symptom | Look at |
|---|---|
| `nan` rewards at the start | normal until the first episodes end |
| first Warp run prints nothing | kernels compile for minutes; check GPU activity |
| "nefc overflow" on Warp | constraints are dropped; raise `cfg.mujoco.njmax` |
| a reward or state never changes | the tensor was replaced or not refreshed in `step()` |
| robot starts in the wrong pose, or jumps up | root reset order, or a start inside the ground |
| contacts are zero, no termination | the post-constraint call, then body names |
| robot limp | `disable_motors`, `disable_actions` |
| policy learns an absurd posture | the input at which its reward peaks |
| a config change does nothing | whether anything reads the field |
| engines differ only after contact | drop, slide and impact tests without a policy |

## Setup problems

Setup is in `README_MUJOCO.md`. `pyproject.toml` and `uv.lock` are the only source of
dependencies; use `uv sync --frozen` with the extras you need (`gpu`, `vsim`).

- Wrong interpreter: `uv run --frozen python --version` must say 3.11.
- No CUDA: check `nvidia-smi` and `torch.cuda.is_available()`. Never add a CPU fallback.
- VSim license or loader errors: `thirdparty/README.md`. Never print the license.
- macOS viewer: needs `mjpython`, or use `--headless`.
