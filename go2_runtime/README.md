# go2_runtime

A small program that runs a Unitree Go2 EDU from its Jetson, with as little of
Unitree's software involved as possible. It speaks the robot's own message
protocol through the open-source CycloneDDS library and does not use Unitree's
SDK. This folder does not depend on the rest of QGym, so it can be copied to the
Jetson on its own.

- `go2d` takes over the motors and commands them at 500 Hz.
- `go2ctl` lists Unitree's services and switches them on or off.

**Status:** tested against a fake robot and Unitree's simulator only. It has not
run on a Go2 or been built on its Jetson yet, and it cannot run policies.

| Document | Content |
|---|---|
| [docs/go2.md](docs/go2.md) | how the robot works and the first robot session |
| [docs/policy.md](docs/policy.md) | the policy file that QGym exports, and how to run it |
| [docs/development.md](docs/development.md) | design decisions, simulator, sources |

## Build

Needs git, CMake 3.16 and a C++17 compiler. CycloneDDS is fetched and built too.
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
sudo build/go2d eth0         # take over the motors
build/go2ctl eth0 restore    # give the robot back to Unitree's controller
```

`go2d` refuses to start unless the robot is lying down. It switches off voice and
chat, starts sending damping commands, and only then stops Unitree's controller.

| Remote | Action |
|---|---|
| A | stand up |
| B | sit down, then relax |
| X | damp at once |

It also damps when the robot tips past 60 degrees, when sensor data stops for
20 ms, and for two seconds before it exits. Press A to leave damping.

## Code

| File | Purpose |
|---|---|
| `src/controller` | modes and joint targets, no I/O |
| `src/robot` | motor commands and sensor data |
| `src/service` | Unitree's request/response services |
| `idl/` | message layouts |
| `tests/fake_robot` | a Go2 stand-in that enforces the motor cutoff |
| `tools/simulate.py` | Unitree's simulator as a test robot |

## Next

1. List and silence the services on the robot, from a PC. This tests the likely fix
   for the random talking and is low risk.
2. Build on the Jetson and do the rest of the first robot session.
3. Load and run exported policies, first in the simulator.
4. Record all sensor data, commands and policy inputs and outputs to files.
5. Start at boot, and start and stop from the remote.
6. Decide which other services to switch off, such as updates and the app link.
