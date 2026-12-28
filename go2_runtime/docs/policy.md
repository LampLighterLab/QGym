# Running our walking policies

QGym exports a policy as one file, and `go2d -p FILE` runs it.

```bash
# in QGym
uv run scripts/export_policy.py --task go2trot   # the latest go2trot run
uv run scripts/export_policy.py --task go2trot --experiment_name go2trot_retuned/warp_seed1 \
    --load_run Dec26_14-27-04_ --current_code
```

This writes `policy_<iteration>.onnx` next to the checkpoint. The controller and
settings come from the code saved with the training run, so later edits in QGym do not
change an older policy. Runs from before 2026-12-26 have no separate controller saved
and need `--current_code`.

## The file

An ONNX model of one whole control step: observations, network, action scaling, gait
clock and joint order are all inside. Every input and output is a row of floats.

| Input | Size | Content |
|---|---|---|
| `quaternion` | 4 | from the robot, w x y z |
| `gyroscope` | 3 | from the robot, rad/s |
| `q`, `dq` | 12 | from the robot, in motor order |
| `command` | 3 | forward, left, turn left (m/s, m/s, rad/s) |
| any other | | remembered state, such as `phase` |

| Output | Size | Content |
|---|---|---|
| `joint_targets` | 12 | rad, in motor order |
| `kp`, `kd` | 12 | gains, in motor order |
| `observations` | | what the network saw, for the log |
| `next_NAME` | | the state to pass in as `NAME` in the next step |

Everything else is in the model's metadata, as text with spaces between numbers:

| Key | Content |
|---|---|
| `format` | version of this layout, now 1 |
| `rate_hz` | how often to run the step |
| `motors` | joint names in motor order |
| `command_min`, `command_max` | range of commands seen in training |
| `observations` | names and sizes, such as `phase_obs:2` |
| `start.NAME` | state when the policy starts |
| `check.NAME` | a 2 s simulated run: the inputs and the expected `joint_targets` |
| `task`, `checkpoint`, `controller`, `commit`, `exported` | where it came from |

## How `go2d` uses it

- It refuses a file with another `format`, other `motors`, an unknown input that has no
  `start.` value, a rate that does not divide 500 Hz, or a `check` run that is off by more
  than 0.001 rad.
- It loads the `start.` values each time the policy takes over.
- The sticks cover the training range of commands. It damps if a target is not finite.
- It does not limit targets to the joint range, unlike our Python deployment. The policy
  was trained without that limit and uses it: its calf targets go up to -0.56 rad, past
  the stop at -0.84, to push harder.
- It logs every input and output by name.

The step runs inside the motor loop. It takes about 17 µs on the development PC, 0.2 ms at
worst. `go2d` prints the slowest step of the `check` run when it starts; on the Jetson,
which has not been measured, this must stay well below the 2 ms motor cycle.

## Which policy

`logs/go2trot_retuned/warp_seed1/Dec26_14-27-04_/model_500.pt`, plus seeds 2 and 3.
The folder is not in git. Policies trained before 2026-12-26 use a different meaning
for their actions and will not work.

In simulation the three seeds survive 90% of episodes on average and track turning well
(0.14 rad/s error). They are weak at speed: at a 2 m/s command they are 1.2 m/s off and
about a third of the robots fall. Keep the forward command below 1 m/s at first, which is
half stick.

They run at 50 Hz with kp 20 and kd 0.5, as in training. The old Python deployment used
100 Hz, kp 30, kd 2 and smoothed targets. Neither has been tested on the robot with
these policies.

`go2d` with seed 1 in Unitree's simulator, on flat ground, 2026-12-26:

| Command | Measured |
|---|---|
| 0.5 m/s forward | 0.16 m/s |
| 1 m/s forward | 0.52 m/s |
| 2 m/s forward | 0.95 m/s |
| 0.5 m/s backward | 0.38 m/s |
| 0.5 m/s left | 0.16 m/s |
| 1.5 rad/s left turn | 1.2 rad/s |
| standing still | drifts backward at 0.11 m/s |

It never fell while walking, in runs of 9 s or less per command.
