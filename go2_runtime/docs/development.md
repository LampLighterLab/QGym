# Development notes

## Tests

| Test | What it covers |
|---|---|
| `test_controller` | modes, buttons, sticks, tipping over, smooth motion, policy timing, checksum against a value from Unitree's SDK |
| `test_policy` | every sensor reaches the right input, command limits, remembered state, files that must be refused |
| `test_log` | saved rows, and rows that cannot be saved |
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
    tools/simulate.py ../../go2-sim/unitree_mujoco --press A@4 Y@7 A@11 --sticks 0.5 0 0
build/go2d lo -d 1 -p POLICY.onnx
```

The robot should rise to about 0.34 m after A, walk after Y and stand still after the
second A. The simulator prints how far it moved in each second. Use another `--domain` and
`-d` for each pair to run several at once.

## Building without internet

Copy `build/_deps/cyclonedds-src` to the Jetson. On a PC the build downloads ONNX Runtime
for the PC, so also download and unpack
[onnxruntime-linux-aarch64-1.32.0.tgz](https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0).
Then point CMake at both:

```bash
cmake -S . -B build -DFETCHCONTENT_SOURCE_DIR_CYCLONEDDS=/path/to/cyclonedds-src \
    -DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME=/path/to/onnxruntime-linux-aarch64-1.32.0
```

ONNX Runtime needs glibc 2.28 and libstdc++ 3.4.22. The Jetson should have 2.31 and 3.4.28.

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
