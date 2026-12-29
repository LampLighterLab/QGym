# What we know about the Go2

Collected 2026-12-26 from public sources and from our own deployment code in
QGym and BigRedGym. Nothing here was measured on our robot for this project.

- **Used**: our earlier Python code relies on it and has walked on the robot
- **Matches SDK**: checked against Unitree's own SDK on a PC
- **Reported**: a third party says so

## Computers

| Part | Address | Role | Can we change its software? |
|---|---|---|---|
| Main computer (RK3588S) | `192.168.123.161` | Unitree's services, Wi-Fi, 4G, Bluetooth, app, motors | No supported access |
| Jetson Orin | `192.168.123.18` | ours | Yes (used) |
| Motor drivers | one in each joint | current control | No |
| Your PC | `192.168.123.99/24` by convention | development | |

`rt/lowcmd` goes over the internal network to `basic_service`, which passes it to
the motors, so that one service has to stay. How it does so is not public: one
[teardown](https://www.simplexitypd.com/blog/unitree-go2-motor-teardown/) only
guesses at a serial link.

### Jetson

- `ssh unitree@192.168.123.18`. The published default password is `123`, also for
  `sudo`. The robot network is on `eth0` (used).
- Python 3.8 and glibc 2.31, so expect an Ubuntu 20.04 toolchain (GCC 9). We have
  not built this project there yet.
- **It has no internet by default**, and our build downloads CycloneDDS. Either
  copy a source tree that already has it (see `docs/development.md`) or share the
  PC's connection as described in BigRedGym's `RUNNING.md`.
- Do not run `apt upgrade`; it can break JetPack and Unitree's services.
- The robot cannot join eduroam. Use the cable, or run on the Jetson untethered.

## Ways to replace Unitree's software

1. **Run ours on the Jetson and switch theirs off (this project).** Uses supported
   interfaces only, and `go2ctl` can switch everything back on.
2. **Replace the programs on the main computer.** Needs root, which people have
   only obtained through security holes that Unitree keeps closing, and a way to
   drive the motors that nobody has published.
3. **Replace the main computer or drive the motors directly.** Unitree's motor SDK
   lists the GO-M8010-6, A1 and B1 motors, not the Go2's. This would be a hardware
   project.

## Services

Names come from a [third-party list](https://note.com/npaka/n/n7c177c8bf7f5?hl=en).
Run `go2ctl INTERFACE services` for the real list on a given robot.

| Service | Purpose | `go2d` |
|---|---|---|
| `basic_service` | motors and sensors | needs it |
| `mcf` (`sport_mode` before firmware 1.1.6) | Unitree's walking controller | stops it |
| `vui_service` | "offline voice service" | switches it off |
| `chat_go` | chat | switches it off |
| `obstacles_avoidance`, `utrack` | avoidance, following | leaves it |
| `video_hub`, `unitree_lidar` | camera, lidar | leaves it |
| `webrtc_bridge` | link to the phone app | leaves it |
| `ota_box` | firmware updates | leaves it |
| `net_switcher` | network | leaves it |

Our robot uses the name `mcf`, so its firmware should be 1.1.6 or later.

### The talking

`vui_service` is the likely cause, but this is not confirmed. A Go2 Pro owner
reported the robot speaking and then rolling over by itself, and stopped it in the
phone app under Data, Audio, Voice assistant. If Unitree has protected the service
from being switched off, its volume can be set to 0 through the `vui` service below.

## Request/response protocol (matches SDK)

Publish `unitree_api::msg::dds_::Request_` on `rt/api/NAME/request` and read
`Response_` on `rt/api/NAME/response`. The response repeats the request's
`identity.id`. Parameters and data are JSON; `status.code` 0 means success. Wait
until both topics have a match before sending, or the request is lost.

| Service | API id | Parameter | Answer |
|---|---|---|---|
| `robot_state` | 1001 switch | `{"name":"vui_service","switch":0}` | `{"status":0}` on, `1` off, `5` protected |
| `robot_state` | 1003 list | `{}` | `[{"name":..,"status":..,"protect":..}]` |
| `motion_switcher` | 1001 check | `{}` | `{"form":"0","name":"mcf"}`, empty name when stopped |
| `motion_switcher` | 1002 select | `{"name":"mcf"}` | |
| `motion_switcher` | 1003 release | `{}` | |
| `vui` | 1001 / 1002 set / get enable | `{"enable":0}` | |
| `vui` | 1003 / 1004 set / get volume | `{"volume":0}` | |

## Motor commands and sensor data

- `rt/lowcmd` and `rt/lowstate`, layouts in `idl/unitree_go.idl` (matches SDK).
  Unitree's examples send commands every 2 ms.
- Motor order is FR, FL, RR, RL, each hip, thigh, calf. Angles are in radians and
  the quaternion is w, x, y, z (used).
- Torque = `tau + kp * (q - measured q) + kd * (dq - measured dq)`, computed in the
  motor drivers.
- Commands are ignored while Unitree's controller runs
  ([reported](https://github.com/idra-lab/go2_hardware_interface)).
- After it stops, a gap of about 20 ms between commands cuts motor power until
  Unitree's controller runs again (reported, same source; only one source). Never
  make a blocking call in the code that sends commands. QGym's Python version does
  so in its emergency stop.
- A command with a wrong checksum is dropped silently (reported). The checksum
  covers the padding bytes, which must be zero. Ours matches Unitree's SDK.
- Our Python code waits 5 s after its last command before selecting `mcf` again,
  so that Unitree's controller can start (used).

| Joint | Limits (rad) | Torque limit (Nm) |
|---|---|---|
| Hip | -1.05 to 1.05 | 23.7 |
| Front thigh | -1.57 to 3.49 | 23.7 |
| Rear thigh | -0.52 to 4.54 | 23.7 |
| Calf | -2.72 to -0.84 | 45.4 |

## Remote control

`wireless_remote` in the sensor data is 40 bytes (used).

| Bytes | Content |
|---|---|
| 2 | bits 0 to 7: R1, L1, Start, Select, R2, L2, F1, F3 |
| 3 | bits 0 to 7: A, B, X, Y, Up, Right, Down, Left |
| 4, 8, 12, 20 | little-endian floats from -1 to 1: left x, right x, right y, left y |

Forward speed is `+left y`. **Sideways speed is `-left x` and turning is
`-right x`**; BigRedGym found and fixed the reversed signs on the real robot.

We do not know what these bytes contain when the remote is switched off or out of range.
If they keep their last values, a walking robot keeps walking.

## Security

Messages are not authenticated, so any device on the robot's internal network can
command the motors. Several remote takeover bugs are public, some fixed only in
firmware 1.1.13 ([report](https://boschko.ca/unitree-go2-rce/)). Keep the robot off
shared networks.

## First session on the robot

Steps 1 and 2 work from a PC on the cable, with nothing installed on the robot.
Hang the robot in a harness for the rest and keep the power button in reach.

1. `go2ctl INTERFACE services`. Save the output and note the firmware version.
2. `go2ctl INTERFACE quiet`. Check that the robot no longer reacts to its wake word
   and that the remote still works. Restart it and list the services again.
3. `sudo go2d eth0` on the Jetson with the robot lying down. The legs should resist
   slowly when moved. Check that the worst gap stays well under 20 ms for ten
   minutes.
4. Press X, then A, B and A again, then X while it stands.
5. Kill `go2d` with `kill -9` while it stands, to see what the motors do. Then try
   `go2ctl eth0 restore`.
6. While it stands, hold the left stick half forward and switch the remote off. Then look
   at `remote` in the log. Do not walk without the harness before this is clear.
7. Start `go2d` with a policy and check the slowest step that it prints. Then press A and
   Y and walk slowly, forward and turning first; sideways is where our policies fall.

This answers our open questions: whether `vui_service` is the voice, whether
switches survive a restart, whether the 20 ms cutoff is real, what a lost remote looks
like, and whether anything we need depends on a service we switch off.
