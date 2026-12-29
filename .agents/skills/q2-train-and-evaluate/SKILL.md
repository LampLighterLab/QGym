---
name: q2-train-and-evaluate
description: Train, resume, play, evaluate, benchmark, or export Q2 policies, find runs and checkpoints, or prepare a Go2 policy for the robot with go2_runtime.
---

# Q2 Train and Evaluate

On the shared workstation, run everything heavy through the guard described in
`AGENTS.md`: `python3 scripts/run_resource_limited.py run -- COMMAND`. It takes one job at
a time and refuses to start next to a running training.

## Train

```bash
uv run --frozen scripts/train.py --task TASK --backend warp --headless
```

- `--backend` is `mujoco` (CPU), `warp` (GPU) or `vsim` (GPU, licensed, needs
  `uv run --extra vsim`). Add `--disable_wandb` for trials.
- Runs are saved in `logs/<experiment_name>/<time>_<run_name>/`, with a copy of the code.
- With `--resume`, `--max_iterations` counts additional iterations.
- Rewards print `nan` until the first episodes end. The first Warp run compiles for
  minutes without output.

## Play and evaluate

- `scripts/play.py` plays a policy. Warp has no viewer; use `mujoco` or `vsim`.
- `scripts/eval_go2_policy.py` compares Go2 policies, `scripts/eval_policy.py` any other.
  Both write artifacts. Use the same settings for every policy that you compare.
- `scripts/pendulum_fidelity.py` and `scripts/mini_cheetah_fidelity.py` compare engines
  without a policy.
- A policy from an older run may need that run's configs: `--original_cfg`.
- Pick the checkpoint by a rule chosen beforehand, not by its score in the comparison.

## Bring a Go2 policy to the robot

1. Compare it on Warp and another engine, with fixed commands from standing to full speed.
2. `scripts/export_policy.py --task go2trot --load_run RUN` writes one `.onnx` file and
   checks it against a simulated run.
3. Walk with it under `go2d` in Unitree's simulator; see `go2_runtime/docs/development.md`.
4. On the robot, follow the first session in `go2_runtime/docs/go2.md`. Never run `go2d`
   or `go2ctl` on a robot's interface without being asked.

`go2_runtime/CLAUDE.md` holds the rules for that folder, and
`go2_runtime/docs/architecture.md` the plan.
