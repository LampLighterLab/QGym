---
name: q2-task-authoring
description: Add or change a Q2 robot, task, asset, config, or registry entry. Use for new URDFs, fixed-base or legged tasks, task variants, step hooks, code that must also run on the robot, and registration.
---

# Q2 Task Authoring

Read the Architecture section of `README_MUJOCO.md` first. It shows the class line, the
control step, and where to put something new. `Go2Trot` in `gym/envs/go2/go2trot.py` is
the example to copy.

## Task class

- One straight line: `TaskSkeleton`, `BaseTask`, `LeggedRobot`, task. Extend `BaseTask`
  for a base fixed to the world and `LeggedRobot` for a free one. Do not add a parallel
  class or a second hierarchy for the robot's code.
- Everything about a task is in its own class. Move code up only when every robot below
  needs it.
- Change behaviour through the hooks of `step()`. Do not override `step()`.
- Mark a hook with `@on_robot` when the policy needs it on the robot, and list what it
  remembers in `robot_state`. Create those values in `_init_buffers()` only.
- Write observations as properties. Compute values that only rewards use in the rewards.
- No engine imports and no positional joint slices. Cache index groups from
  `robot_layout` at setup.

## Asset

- Put the URDF under `resources/robots/<robot>/`. Every actuated joint needs finite
  position, effort and velocity limits, and every link a physically valid inertia.
- Use `.stl` or `.obj` visuals; MuJoCo drops `.dae`. Each file stays below 100 KiB.
- Define `asset.robot_layout` with exact joint names and body groups. Its order is part of
  every trained policy.

## Config and registration

- Subclass the nearest environment and runner configs, and set only what differs.
- Set `ctrl_frequency` and `desired_sim_frequency`; the time steps are derived.
- Every scaled observation and action needs an entry in `scaling`.
- Register the task in all four dictionaries of `gym/envs/__init__.py`. A wrong entry
  fails at import.

## Prove it

1. Tests for the layout, limits and reward shapes, and for each reward's best value.
2. The default test suite, then a CPU smoke training:

   ```bash
   uv run --frozen scripts/train.py --task TASK --backend mujoco --num_envs 8 \
       --max_iterations 2 --headless --disable_wandb
   ```

3. Warp and VSim, once the CPU works.
4. For a Go2 policy, `scripts/export_policy.py`. It fails when a hook reads something that
   the robot does not have, or when a needed hook is not marked.
