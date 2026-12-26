# Running our walking policies

QGym exports a policy as one file. `go2d` cannot load it yet; this describes the file
and how `go2d` should use it.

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

## How `go2d` should use it

- Refuse a file with another `format`, other `motors`, an unknown input that has no
  `start.` value, or a `check` run that is off by more than 0.001 rad.
- Load the `start.` values each time the policy takes over.
- Limit the command to the training range, and damp if a target is not finite.
- Copy into the input buffers; do not replace them. ONNX Runtime keeps pointing at the
  old memory.
- Log every input and output by name.

One step takes about 17 µs on the development PC, 0.2 ms at worst. If the Jetson stays
well below the 2 ms motor cycle, the step can run inside the motor loop, without
another thread. This has not been measured. The prebuilt ONNX Runtime 1.32 for ARM
needs glibc 2.28; the Jetson should have 2.31.

## Which policy

`logs/go2trot_retuned/warp_seed1/Dec26_14-27-04_/model_500.pt`, plus seeds 2 and 3.
The folder is not in git. Policies trained before 2026-12-26 use a different meaning
for their actions and will not work.

In simulation the three seeds survive 90% of episodes on average and track turning well
(0.14 rad/s error). They are weak at speed: at a 2 m/s command they are 1.2 m/s off and
about a third of the robots fall. Limit the forward command to about 1 m/s at first.

They run at 50 Hz with kp 20 and kd 0.5, as in training. The old Python deployment used
100 Hz, kp 30, kd 2 and smoothed targets. Neither has been tested on the robot with
these policies.
