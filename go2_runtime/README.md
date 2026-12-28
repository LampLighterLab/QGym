# go2_runtime

A small program that runs a Unitree Go2 EDU from its Jetson, with as little of
Unitree's software involved as possible. It speaks the robot's own message
protocol through the open-source CycloneDDS library and does not use Unitree's
SDK. This folder does not depend on the rest of QGym, so it can be copied to the
Jetson on its own.

- `go2d` takes over the motors, commands them at 500 Hz and runs our walking policies.
- `go2ctl` lists Unitree's services and switches them on or off.

**Status:** tested against a fake robot and Unitree's simulator only. It has not
run on a Go2 or been built on its Jetson yet.

| Document | Content |
|---|---|
| [docs/architecture.md](docs/architecture.md) | how the parts fit together, what is implemented where, and the plan |
| [docs/go2.md](docs/go2.md) | how the robot works and the first robot session |
| [docs/policy.md](docs/policy.md) | the policy file that QGym exports, and how to run it |
| [docs/development.md](docs/development.md) | tests, simulator, offline build, sources |

## Build

Needs git, CMake 3.16 and a C++17 compiler. CycloneDDS and ONNX Runtime are fetched.
Run all commands from this folder.

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Use

On the Jetson the robot is on `eth0`. `go2ctl` also works from a PC on the robot's
cable, with the PC's own interface name.

```bash
build/go2ctl eth0 services   # list services, changes nothing
build/go2ctl eth0 quiet      # switch off voice and chat
sudo build/go2d eth0 -p policy_500.onnx   # take over the motors
build/go2ctl eth0 restore    # give the robot back to Unitree's controller
```

Without `-p` the robot can only stand and sit. `docs/policy.md` says how to export a
policy. `go2d` refuses to start unless the robot is lying down. It switches off voice and
chat, starts sending damping commands, and only then stops Unitree's controller.

| Remote | Action |
|---|---|
| A | stand up; while walking, brake for a second and stand still |
| B | sit down, then relax |
| Y | walk, once the robot stands |
| X | damp at once |
| left stick | forward and backward, left and right |
| right stick | turn |

Full stick is the fastest command seen in training, 2 m/s forward for go2trot. That
policy is weak at speed, so stay below half at first.

It also damps when the robot tips past 60 degrees, when sensor data stops for
20 ms, when a policy gives an unusable target, and for two seconds before it exits.
Press A to leave damping.

## Logs

Every run writes `logs/DATE_TIME.log` in the folder where `go2d` was started: one row per
motor cycle with the sensors, the remote, the command and every policy input and output.
It takes about 2 GB per hour with a policy. A separate thread saves it, so the disk never
delays the motors; `go2d` reports rows that it could not save.

```bash
python tools/read_log.py logs/2027-01-05_14-00-00.log   # needs numpy
```

`read_log()` in that file returns the rows as a numpy array with named columns. Times are
in seconds since the start, joints in motor order, and `policy_steps` goes up by one at
every policy step.

## Code

| File | Purpose |
|---|---|
| `src/controller` | modes and joint targets, no I/O |
| `src/policy` | loads, checks and runs a policy file |
| `src/log` | saves rows without delaying the motors |
| `src/robot` | motor commands and sensor data |
| `src/service` | Unitree's request/response services |
| `idl/` | message layouts |
| `tests/fake_robot` | a Go2 stand-in that enforces the motor cutoff |
| `tests/tiny_policy.onnx` | a policy that can be computed by hand, from `make_tiny_policy.py` |
| `tools/simulate.py` | Unitree's simulator as a test robot |
| `tools/read_log.py` | reads a log into numpy |
