# Development notes

## Design decisions

- **On the Jetson, not on the main computer.** See "Ways to replace Unitree's
  software" in `go2.md`.
- **CycloneDDS directly, not Unitree's SDK.** The SDK's core is a closed 29 MB
  library. The message layouts are public, so we do not need it. Version 0.10.2 is
  the one Unitree uses.
- **C++17, not Python.** QGym's Python loop sends a command every 10 ms. With a
  reported 20 ms cutoff, one late cycle is enough to lose the motors.
- **One thread owns the motors.** It polls the sensors, decides and sends, with no
  locks and no blocking calls. Slow work belongs in other threads.
- **Damping commands start before Unitree's controller is stopped**, so there is no
  gap at the handover. The robot must be lying down because it goes limp there.
- **`src/controller` has no I/O**, so its behaviour can be tested without a robot.
- **Stand and sit** use the postures and gains (kp 60, kd 5) from Unitree's
  `go2_stand_example`.

## Tests

| Test | What it covers |
|---|---|
| `test_controller` | modes, buttons, tipping over, smooth motion, checksum against a value from Unitree's SDK |
| `test_loopback` | the real `go2d` program against `tests/fake_robot`, which rejects bad checksums and cuts the motors after a 20 ms gap |

They use domain 77 on `lo`, so they cannot reach a robot. The 20 ms rule in the fake
robot is the reported one, not a measured one.

## Simulator

`tools/simulate.py` puts Unitree's own Go2 model, simulator code and Python SDK on
the other end, without a window. From this folder, to set it up next to QGym:

```bash
mkdir -p ../../go2-sim && cd ../../go2-sim
git clone --depth 1 --branch 0.10.2 https://github.com/eclipse-cyclonedds/cyclonedds.git
cmake -S cyclonedds -B cyclonedds/build -DCMAKE_INSTALL_PREFIX=$PWD/install \
    -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_EXAMPLES=OFF -DENABLE_SSL=OFF -DENABLE_SECURITY=OFF
cmake --build cyclonedds/build -j4 --target install
git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git
git clone --depth 1 https://github.com/unitreerobotics/unitree_mujoco.git
uv venv --python 3.11
CYCLONEDDS_HOME=$PWD/install uv pip install --python .venv/bin/python \
    cyclonedds==0.10.2 numpy mujoco pygame
cd ../QGym/go2_runtime
```

Keep `--python`. Without it `uv` installs into whichever environment is active, and
a VS Code terminal may have another project's environment active.

Then, in two terminals, starting `go2d` within a few seconds:

```bash
PYTHONPATH=../../go2-sim/unitree_sdk2_python ../../go2-sim/.venv/bin/python \
    tools/simulate.py ../../go2-sim/unitree_mujoco --press A@4 B@9
build/go2d lo 1
```

The robot should rise to about 0.34 m after A and lie down again after B.

## Building without internet

CycloneDDS is downloaded once into `build/_deps/cyclonedds-src`. To build on the
Jetson, copy that folder along and point CMake at it:

```bash
cmake -S . -B build -DFETCHCONTENT_SOURCE_DIR_CYCLONEDDS=/path/to/cyclonedds-src
```

## Related code

| Where | What |
|---|---|
| QGym `go2_deploy/`, `README_DEPLOY.md` | our Python deployment, to be removed once `go2d` has walked on the robot |
| BigRedGym `go2_deploy/`, `DEPLOY.md`, `RUNNING.md` | newer Python deployment that has walked untethered; starting from the remote, policy bundles, logs, Jetson setup |

BigRedGym's "hold pose" mode (`INTERMEDIATE`) commands a standing robot towards
straight legs. Avoid it there; QGym has the fix.

## Sources

| Source | Used for |
|---|---|
| [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) `be1afa8`, [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) `65691c8` | protocol, examples |
| [unitree_ros2](https://github.com/unitreerobotics/unitree_ros2) `668d1ec` | message layouts |
| [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) `1eb6642` | simulator |
| [go2_hardware_interface](https://github.com/idra-lab/go2_hardware_interface) `a85f46f` | motor cutoff, handover, checksum padding |
| [Quick start notes](https://note.com/npaka/n/n7c177c8bf7f5?hl=en) | service names |
| [Go2 quick start](https://github.com/vives-mechatronics/unitree-go2-quickstart) | network layout |
| [Security report](https://boschko.ca/unitree-go2-rce/) | topics, unauthenticated messages |
| [Unitree's documentation](https://support.unitree.com/home/en/developer) | needs a browser; `RobotStateClient` and "Basic motion control" are the relevant pages |
| [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab), [rl_sar](https://github.com/fan-ziqi/rl_sar) | not studied; other C++ policy runners to compare with |
