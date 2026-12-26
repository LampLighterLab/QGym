# Running our walking policies

`go2d` cannot run a policy yet. These are the facts needed to add it, taken from
QGym at `c3512c4` (`gym/envs/go2/go2trot_config.py`, `go2_deploy/`).

## Which policy

QGym, `logs/go2trot_retuned/warp_seed1/Dec26_14-27-04_/model_500.pt`, plus seeds 2
and 3. This folder is not in git. Policies trained before 2026-12-26 use a different
meaning for their actions and will not work.

In simulation the three seeds survive 90% of episodes on average and track turning
well (0.14 rad/s error). They are weak at speed: at a 2 m/s command they are
1.2 m/s off and about a third of the robots fall. Limit the forward command to about 1 m/s at first.

## Network

Plain fully connected: 48 inputs, 256, 256, 128, 12 outputs, with ELU between
layers and no input normalisation. The weights are `NN.0`, `NN.2`, `NN.4` and `NN.6`
in the checkpoint's `actor_state_dict`. That is 113 thousand numbers, small enough
to evaluate with a short loop, so no PyTorch or ONNX is needed on the robot.

## Inputs, in this order

Each value is divided by its scale.

| Input | Size | Scale |
|---|---|---|
| gyroscope, body frame | 3 | 0.3 |
| gravity direction in the body frame, (0, 0, -1) when level | 3 | 1 |
| command: forward, left, turn left (m/s, m/s, rad/s) | 3 | 3, 1, 3 |
| joint angle minus default posture | 12 | hip 1.0472, thigh 2.53075, calf 0.94247 |
| joint speed | 12 | hip 2, thigh 2, calf 4 |
| previous target minus default posture | 12 | hip 0.2, thigh 0.3, calf 0.3 |
| sin and cos of the gait phase | 2 | 1 |
| gait frequency in Hz | 1 | 1 |

The gait phase advances by `2 pi * frequency * dt`. Training used 1 to 3 Hz; QGym
deploys with 2 Hz.

## Output

`target = default posture + output * scale`, with the scales from "previous target".
Default posture: hip 0, thigh 0.96, calf -1.36.

## Joint order

The policy uses FL, FR, RL, RR. The robot uses FR, FL, RR, RL. Swap left and right
in each pair; the same swap converts both ways.

## Rate and gains

| | Training | QGym's Python deployment |
|---|---|---|
| Policy rate | 50 Hz | 100 Hz |
| Stiffness (kp) | 20 | 30 |
| Damping (kd) | 0.5 | 2 |
| Smoothing of targets | none | moving average, factor 0.1 |

Start from the training values. Neither set has been tested on the robot with this
policy.

## Suggested design

Run the policy in its own 50 Hz thread. The motor loop keeps sending the latest
target at 500 Hz, so a slow policy step can never cause a gap, and damps if the
target gets older than about 60 ms. Store the weights together with the scales,
posture, gains and rate in one file, so they cannot drift apart; BigRedGym's
`go2_deploy/policy_bundle.py` does this for the Python version.

To check it, compare inputs and outputs with QGym's `go2_deploy` on the same sensor
data, then run it in the simulator.
