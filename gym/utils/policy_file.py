"""Write a trained Go2 policy as the one file that go2_runtime runs.

The file is an ONNX model of one whole control step: the task's controller and
actor, reading and writing in the Go2's own order. Its metadata holds everything
else as text. go2_runtime/docs/policy.md describes the format.
"""

import onnx
import onnxruntime
import torch

FORMAT = 1
# Joint error in the recorded run that go2d also accepts.
TOLERANCE = 1e-3  # rad

# The order of the Go2's motors in its own messages.
MOTORS = [
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
]
SENSORS = ["quaternion", "gyroscope", "q", "dq", "command"]


class Go2Policy(torch.nn.Module):
    """RobotStep with the quaternion and joint order of the Go2's messages."""

    def __init__(self, step, task):
        super().__init__()
        if task.domain_randomizer.episode_scale("p_gains") is not None:
            raise ValueError("Build the task without domain randomization to export it")
        joints = list(task.dof_names)
        self.step = step
        self.from_motors = [MOTORS.index(joint) for joint in joints]
        self.to_motors = [joints.index(motor) for motor in MOTORS]
        self.register_buffer("kp", task.p_gains[:1, self.to_motors].clone())
        self.register_buffer("kd", task.d_gains[:1, self.to_motors].clone())

    def forward(self, quaternion, gyroscope, q, dq, command, state):
        inputs = {
            "base_quat": quaternion[:, [1, 2, 3, 0]],
            "base_ang_vel": gyroscope,
            "dof_pos": q[:, self.from_motors],
            "dof_vel": dq[:, self.from_motors],
            "commands": command,
        }
        joint_targets, obs, state = self.step(inputs, state)
        return joint_targets[:, self.to_motors], self.kp + 0, self.kd + 0, obs, state

    def read_sensors(self, task):
        """What the Go2 would measure in the task's current state."""
        return {
            "quaternion": task.base_quat[:, [3, 0, 1, 2]].clone(),
            "gyroscope": task.base_ang_vel.clone(),
            "q": task.dof_pos[:, self.to_motors].clone(),
            "dq": task.dof_vel[:, self.to_motors].clone(),
            "command": task.commands.clone(),
        }


@torch.no_grad()
def record_run(policy, task, actor, actor_cfg, steps=100):
    for name, value in policy.step.start_state().items():
        getattr(task, name)[:] = value
    half_speed = torch.tensor(command_limits(task)[1]) / 2
    # The robot's cycle starts with this hook, where a simulated step ends.
    task._post_decimation_step()

    recorded = {name: [] for name in [*SENSORS, "joint_targets"]}
    for index in range(steps):
        task.commands[:] = half_speed * (index >= steps // 2)
        for name, value in policy.read_sensors(task).items():
            recorded[name].append(value)

        obs = task.get_states(actor_cfg["obs"])
        task.set_states(actor_cfg["actions"], actor.act_inference(obs))
        task.step()
        joint_targets = task.dof_pos_target + task.default_dof_pos
        recorded["joint_targets"].append(joint_targets[:, policy.to_motors])
    return {name: torch.cat(values) for name, values in recorded.items()}


def command_limits(task):
    """The slowest and fastest commands seen in training: forward, left, turn left."""
    forward = task.command_ranges["lin_vel_x"]
    left, turn = task.command_ranges["lin_vel_y"], task.command_ranges["yaw_vel"]
    return [min(forward), -left, -turn], [max(forward), left, turn]


def write_policy_file(path, policy, task, actor_cfg, recorded, provenance):
    """Export, prove that the file reproduces the recorded run, then write it."""
    if round(actor_cfg["frequency"] * task.dt, 6) != 1:
        raise ValueError("The actor must run once per control step to be exported")
    state = policy.step.start_state()
    sensors = {name: recorded[name][:1] for name in SENSORS}
    # Torch hides a hook's own error, such as a missing name, when it exports.
    policy.eval()(**sensors, state=state)
    program = torch.onnx.export(
        policy,
        kwargs={**sensors, "state": state},
        input_names=[*SENSORS, *state],
        output_names=[
            "joint_targets",
            "kp",
            "kd",
            "observations",
            *(f"next_{name}" for name in state),
        ],
        dynamo=True,
        verbose=False,
    )
    model = program.model_proto
    low, high = command_limits(task)
    observations = [
        f"{name}:{task.get_state(name).shape[1]}" for name in actor_cfg["obs"]
    ]
    metadata = {
        "format": str(FORMAT),
        "rate_hz": _text([1 / task.dt]),
        "motors": " ".join(MOTORS),
        "command_min": _text(low),
        "command_max": _text(high),
        "observations": " ".join(observations),
        **{f"start.{name}": _text(value) for name, value in state.items()},
        **{f"check.{name}": _text(value) for name, value in recorded.items()},
        **provenance,
    }
    onnx.helper.set_model_props(model, metadata)
    contents = model.SerializeToString()

    error = replay_error(contents)
    if error > TOLERANCE:
        raise ValueError(
            f"The exported policy is off by {error:.1e} rad in simulation. Does the "
            "robot need a hook that is not marked @on_robot?"
        )
    path.write_bytes(contents)
    return error


def replay_error(contents):
    """Largest joint error when a policy file replays its own recorded run."""
    session = onnxruntime.InferenceSession(contents)
    metadata = session.get_modelmeta().custom_metadata_map
    shapes = {value.name: value.shape for value in session.get_inputs()}

    def numbers(key):
        return torch.tensor([float(number) for number in metadata[key].split()])

    state = {
        name: numbers(f"start.{name}").reshape(shape).numpy()
        for name, shape in shapes.items()
        if name not in SENSORS
    }
    recorded = {
        name: numbers(f"check.{name}").reshape(-1, *shapes[name]).numpy()
        for name in SENSORS
    }
    expected = numbers("check.joint_targets").reshape(-1, 1, len(MOTORS)).numpy()

    names = [output.name for output in session.get_outputs()]
    error = 0.0
    for index in range(len(expected)):
        sensors = {name: values[index] for name, values in recorded.items()}
        outputs = dict(zip(names, session.run(None, {**sensors, **state})))
        state = {name: outputs[f"next_{name}"] for name in state}
        difference = abs(outputs["joint_targets"] - expected[index])
        error = max(error, float(difference.max()))
    return error


def _text(numbers):
    return " ".join(f"{number:.9g}" for number in torch.as_tensor(numbers).flatten())
