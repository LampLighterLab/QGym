# Architecture and plan

A walking policy is developed in one place, the QGym environment, and one small program
runs it on the robot. Three parts own different decisions:

- **QGym owns how the robot walks.** Gains, control rate, gait clock, observations and
  command range are set in the environment, trained with, and exported together.
- **`go2d` owns when it walks and when it stops.** It commands the motors, reads the
  remote, stands, sits and damps.
- **Unitree's software only passes messages on.** Its walking controller is stopped.
  `basic_service` and the motor drivers stay, because we cannot replace them.

## Overview

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TB
    subgraph pc["Development PC, QGym in Python: owns HOW the robot walks"]
        direction LR
        environment["<b>Environment</b><br/>gains, rate, gait clock,<br/>observations, command range"]
        training["<b>Training</b><br/>simulators, rewards,<br/>randomization"]
        export["<b>Export</b><br/>one control step in one file,<br/>checked against simulation"]
        environment --> training --> export
    end

    subgraph jetson["Jetson, go2_runtime in C++: owns WHEN it walks and stops"]
        direction LR
        go2d["<b>go2d</b><br/>stands, sits, walks, damps;<br/>commands the motors at 500 Hz"]
        logs["<b>Logs</b><br/>every motor cycle"]
        go2ctl["<b>go2ctl</b><br/>switches Unitree's<br/>services by hand"]
        go2d --> logs ~~~ go2ctl
    end

    subgraph main["Main computer, Unitree: passes messages on"]
        direction LR
        basic["<b>basic_service</b><br/>carries commands<br/>and sensor data"]
        other["<b>Left running</b><br/>app link, updates, camera,<br/>lidar, network"]
        off["<b>Switched off by go2d</b><br/>walking controller,<br/>voice, chat"]
        basic ~~~ other ~~~ off
    end

    motors["<b>Motor drivers, Unitree</b><br/>turn targets and gains into torque"]

    pc == "policy file (.onnx)" ==> jetson
    jetson == "joint targets, gains" ==> main
    main == "sensors, remote, battery" ==> jetson
    main <==> motors

    classDef ours fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef unitree fill:#ffedd5,stroke:#c2410c,color:#111827
    classDef stopped fill:#f3f4f6,stroke:#6b7280,color:#4b5563,stroke-dasharray:5 4
    classDef layer fill:none,stroke:#9ca3af
    class environment,training,export,go2d,go2ctl,logs ours
    class basic,other,motors unitree
    class off stopped
    class pc,jetson,main layer
```

Blue is ours, orange is Unitree's and still running, dashed grey is Unitree's and
switched off.

The policy file is the only link between QGym and `go2_runtime`. It holds the whole
control step, so `go2d` knows nothing about gaits, observations or gains.
[policy.md](policy.md) describes it.

## Inside `go2d`

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart TB
    subgraph mainThread["Main thread"]
        setup["<b>go2d</b><br/>checks the policy file, stops Unitree's<br/>controller, prints the status"]
    end

    subgraph motorThread["Motor thread, every 2 ms"]
        direction LR
        receive["<b>robot</b><br/>newest<br/>sensor data"]
        controller["<b>controller</b><br/>buttons, mode,<br/>joint targets"]
        policy["<b>policy</b><br/>one control step, while<br/>walking or braking"]
        send["<b>robot</b><br/>sends the<br/>command"]
        row["<b>log</b><br/>copies<br/>one row"]
        receive --> controller --> send --> row
        controller <--> policy
    end

    subgraph logThread["Log thread"]
        save["<b>log</b><br/>writes to disk"]
    end

    mainThread -- "gives control" --> motorThread
    motorThread -- "rows, through memory" --> logThread

    classDef ours fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef layer fill:none,stroke:#9ca3af
    class setup,receive,controller,policy,send,row,save ours
    class mainThread,motorThread,logThread layer
```

Bold names are files in `src/`. Only the motor thread sends motor commands, and nothing in
it waits for the disk, the network or another thread. It damps from its first cycle until
the main thread gives it control, so there is no gap when Unitree's controller stops.

## Where things are implemented

**Does it change how the robot moves while walking? Then it belongs in the environment**, so
that the policy trains with it. `go2d` has no tuning of its own for walking. **Does it
start, stop or protect the robot? Then it belongs in `go2d`.**

### QGym: how it walks

The Architecture section of QGym's `README_MUJOCO.md` shows how these classes fit together.

| What | Where |
|---|---|
| gains, control rate, default posture, command range | `gym/envs/go2/go2trot_config.py` |
| gait clock, observations, anything remembered between steps | the hooks marked `@on_robot`, the properties and `robot_state` of `Go2Trot` in `gym/envs/go2/go2trot.py` |
| rewards, resets, randomization (these never reach the robot) | the rest of `Go2Trot`, `LeggedRobot` and `BaseTask` |
| the control step as the robot runs it | `RobotStep` in `gym/envs/base/robot_step.py` |
| the Go2's joint order, the file's contents and its check run | `gym/utils/policy_file.py` |
| choosing a trained run to export | `scripts/export_policy.py` |

Changes here need a new training run and export, but no change to `go2d`. The exception
is a new sensor: that also changes the file's inputs and `src/policy`.

### `go2_runtime`: when it walks

| What | Where |
|---|---|
| buttons, stick directions, modes, damping | `src/controller` |
| stand and sit postures and their gains | `src/controller` |
| checking and running a policy, scaling the sticks to its command range | `src/policy` |
| timing, threads, start and exit | `src/go2d.cpp` |
| motor command and sensor messages, checksum | `src/robot` |
| switching Unitree's services | `src/service`, used by `go2d` and `go2ctl` |
| which values are logged | `src/go2d.cpp` and `src/policy` |
| saving and reading logs | `src/log`, `tools/read_log.py` |

### Who protects the robot

| Situation | What happens | Owner |
|---|---|---|
| X is pressed | damps until A is pressed | `src/controller` |
| robot tips past 60 degrees | damps | `src/controller` |
| policy gives a target that is not a number | damps | `src/controller` |
| policy file does not reproduce its check run | `go2d` does not start | `src/policy` |
| no sensor data for 20 ms | damps | `src/go2d.cpp` |
| `go2d` is stopped, or its SSH connection ends | damps for two seconds, then exits | `src/go2d.cpp` |
| `go2d` crashes or the Jetson hangs | motors lose power after about 20 ms (reported, not tested) | Unitree |
| remote is off or out of range | **nothing** | nobody yet, see the plan |
| motors are hot or the battery is low | **only logged**; Unitree's firmware may react, we do not know | nobody yet, see the plan |

Unitree's own balance and fall recovery are gone while `go2d` runs, and driving from the
app should be too (not tested).
`go2ctl INTERFACE restore` starts its controller again; `go2d` does not do that when it
exits.

## Design choices

- **On the Jetson, not on the main computer.** The main computer has no supported access.
  See "Ways to replace Unitree's software" in [go2.md](go2.md).
- **CycloneDDS directly, not Unitree's SDK.** The SDK's core is a closed 29 MB
  library. The message layouts are public, so we do not need it. Version 0.10.2 is
  the one Unitree uses.
- **C++17, not Python.** QGym's Python loop sends a command every 10 ms. With a
  reported 20 ms cutoff, one late cycle is enough to lose the motors.
- **The robot runs the code that was trained.** The exported step is made from the task's
  own class, so nothing is written a second time in C++ and nothing has to be
  kept in step by hand.
- **One thread owns the motors.** It polls the sensors, decides and sends, with no
  locks and no blocking calls. Slow work belongs in other threads.
- **The policy runs in that thread too.** A step takes a small part of a cycle, and this
  way it always sees the newest sensor data.
- **ONNX Runtime reads and writes fixed buffers.** Copy into them and never replace them;
  it keeps pointing at the old memory. The log reads the same buffers.
- **Logs are one line of JSON that names the columns, then raw rows.** NumPy reads them
  directly, and a log that was cut off is still readable.
- **A brakes before it stands still.** Going straight from 1 m/s to the standing posture
  made the robot fall over in the simulator.
- **The robot must be lying down when `go2d` starts**, because it goes limp while control
  changes hands.
- **`src/controller` has no I/O**, so its behaviour can be tested without a robot.
- **Stand and sit** use the postures and gains (kp 60, kd 5) from Unitree's
  `go2_stand_example`.

## Plan

Everything above is written and tested against a fake robot and Unitree's simulator.
Nothing has run on the robot. In order:

| | Step | Where | Open questions |
|---|---|---|---|
| 1 | List and silence the services, from a PC. Low risk, and the likely fix for the random talking | `go2ctl` is ready | Is `vui_service` the voice? Do switches survive a restart? |
| 2 | Build on the Jetson and run the tests there | ready | Does it build with GCC 9? |
| 3 | Choose the policy: train at least three seeds, compare them, walk the best one in the simulator | QGym, `tools/simulate.py` | |
| 4 | The harness session in [go2.md](go2.md) | ready | Is the 20 ms cutoff real? What does a lost remote look like? How long does a policy step take? |
| 5 | Damp when the remote is lost | `src/controller` | needs the answer from step 4 |
| 6 | Show motor temperature and battery in the status line | `src/go2d.cpp` | |
| 7 | Short, slow walks without the harness, with someone watching the status line | | How long is the delay from target to motion? Are the logged torques right? |
| 8 | Sit down when the motors are hot or the battery is low | `src/controller` | At which values? The logs from step 7 show what is normal |
| 9 | Remove the old Python deployment | QGym `go2_deploy/`, `README_DEPLOY.md` | |
| 10 | Train for speed, and with the measured delay | QGym | |
| 11 | Start at boot, and start and stop from the remote | `src/go2d.cpp` and a system service on the Jetson | |
| 12 | Decide which other services to switch off, such as updates and the app link | `src/service` | Does anything we need depend on them? |
| 13 | Self-calibration while running | not designed. The policy would have to take the calibrated values as inputs, so it starts in the environment | What is calibrated, and how? |

### What the simulators say about the policies

Measured on 2026-12-28 with nine Go2Trot seeds (two or three of them for the disturbances),
on flat ground without pushes, 200 robots per command for 10 s:

- **No need to retrain before the first session.** Computing torques at 500 Hz instead of
  training's 50 Hz, a 10 ms delay, joint zeros that are off by 0.05 rad, a tilted IMU
  (3 degrees), 20 % weaker gains and slippery ground (friction 0.3) each made at most 3 %
  of the robots fall at up to 2 m/s forward.
- **Sideways is the weak direction.** At 0.4 m/s one seed fell in 60 % of the runs with a
  10 ms delay, another in 40 % with 20 ms. Walk forward and turn first.
- **Seeds differ a lot**: asked for 1 m/s they walk at 0.64 to 0.91 m/s.
- **All of them are slow, and that comes from training**, not from the robot program:
  Unitree's simulator and ours agree.
