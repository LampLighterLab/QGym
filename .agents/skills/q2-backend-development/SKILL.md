---
name: q2-backend-development
description: Change or add a Q2 physics backend. Use for gym/envs/base work on SimBackend, MuJoCo CPU or Warp, VSim, RobotLayout, state tensors, resets, quaternions, contacts, or asset import.
---

# Q2 Backend Development

`AGENTS.md`, "Architectural Contracts", holds the rules: live tensors, canonical order,
write-then-commit resets, scalar-last quaternions, CoM reference points. Read it,
`gym/envs/base/sim_backend.py`, the backend you change and its tests first.

## What the engines do that you would not expect

- MuJoCo's URDF importer drops effort and velocity limits; `urdf_limits.py` reads them
  again. It also merges fixed-linked bodies such as feet, so `fusestatic` is off.
- MuJoCo puts the scalar first in quaternions, angular before linear in body velocities,
  and torque before force in contact arrays.
- Contact forces stay zero until the post-constraint call (`mj_rnePostConstraint`,
  `rne_postconstraint`). Without it terminations never fire.
- Warp's own arrays are zero-copy, but the public tensors are assembled copies. Refresh
  them in `step()` and resets.
- Warp ignores `mjModel.njmax`; pass it to `put_data`. An "nefc overflow" warning means
  dropped constraints, so the physics is wrong.
- VSim orders motors, joints, bodies and sensors independently; route by exact name. Its
  sensor forces are in link axes. It is one engine per process, so close it.

## Change a backend

1. Put what both MuJoCo backends share in `mujoco_backend_base.py`.
2. Add a regression test that fails without the change, for every backend it touches.
3. Prove that a configured engine setting reaches the engine.
4. Run the default, `-m warp` and VSim tests, then the speed check in `AGENTS.md`.

## Add an engine

First write down its conventions: quaternion order, velocity layout, contact force frame,
what the importer drops, and for every public tensor whether it is a view or a copy and
where the copy is refreshed. Then, each step tested before the next:

1. Fixed-base pendulum: setup, step, reset. Fail on unsupported devices.
2. The shared contract and damped-energy tests, through a fixture in `conftest.py`.
3. Lockstep against MuJoCo CPU.
4. Floating base, ground, contacts and partial resets.
5. Named routing, termination and task-level liveness tests.
6. `task_registry.select_backend()`, without a fallback.
7. Speed.
