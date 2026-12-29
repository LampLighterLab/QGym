"""Write tests/tiny_policy.onnx, a policy file simple enough to compute by hand.

    joint_targets = BASE + 0.5 q + 0.1 dq + the sum of WEIGHTS * everything else

Run it from go2_runtime with `uv run tests/make_tiny_policy.py`; it needs only onnx.
"""

from pathlib import Path

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

SIZES = {"quaternion": 4, "gyroscope": 3, "q": 12, "dq": 12, "command": 3, "clock": 1}
WEIGHTS = {
    "quaternion": [0, 0.1, 0.2, 0.3],
    "gyroscope": [0.01, 0.02, 0.03],
    "command": [0.1, 0.4, 0.2],
    "clock": [0.01],
}
BASE = np.tile([0, 0.335, -0.65], 4)
KP = 20 + np.arange(12)
KD = 0.5 + 0.01 * np.arange(12)
CLOCK_START, CLOCK_DECAY = 1.0, 0.5
MOTORS = [
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
]


def recorded_run(steps=4):
    random = np.random.default_rng(0)
    run = {name: random.normal(size=(steps, size)) for name, size in SIZES.items()}
    run["clock"] = CLOCK_START * CLOCK_DECAY ** np.arange(steps)[:, None]
    shared = sum(run[name] @ weights for name, weights in WEIGHTS.items())
    run["joint_targets"] = BASE + 0.5 * run["q"] + 0.1 * run["dq"] + shared[:, None]
    del run["clock"]
    return run


def graph():
    def constant(name, values):
        return numpy_helper.from_array(np.atleast_2d(values).astype(np.float32), name)

    def tensor(name, size):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, size])

    constants = [
        constant("base", BASE),
        constant("half", 0.5),
        constant("tenth", 0.1),
        constant("decay", CLOCK_DECAY),
        constant("kp_values", KP),
        constant("kd_values", KD),
        constant("weights", np.concatenate(list(WEIGHTS.values()))[:, None]),
    ]
    nodes = [
        helper.make_node("Concat", list(WEIGHTS), ["others"], axis=1),
        helper.make_node("MatMul", ["others", "weights"], ["shared"]),
        helper.make_node("Mul", ["q", "half"], ["from_q"]),
        helper.make_node("Mul", ["dq", "tenth"], ["from_dq"]),
        helper.make_node(
            "Sum", ["base", "from_q", "from_dq", "shared"], ["joint_targets"]
        ),
        helper.make_node("Identity", ["kp_values"], ["kp"]),
        helper.make_node("Identity", ["kd_values"], ["kd"]),
        helper.make_node("Mul", ["clock", "decay"], ["next_clock"]),
    ]
    outputs = {"joint_targets": 12, "kp": 12, "kd": 12, "next_clock": 1}
    return helper.make_graph(
        nodes,
        "tiny_policy",
        [tensor(name, size) for name, size in SIZES.items()],
        [tensor(name, size) for name, size in outputs.items()],
        constants,
    )


def text(numbers):
    return " ".join(f"{number:.9g}" for number in np.ravel(numbers))


def main():
    model = helper.make_model(
        graph(), ir_version=10, opset_imports=[helper.make_opsetid("", 20)]
    )
    helper.set_model_props(
        model,
        {
            "format": "1",
            "rate_hz": "50",
            "motors": " ".join(MOTORS),
            "command_min": "-0.5 -0.5 -1.5",
            "command_max": "2 0.5 1.5",
            "start.clock": text(CLOCK_START),
            **{f"check.{name}": text(run) for name, run in recorded_run().items()},
            "checkpoint": "tiny",
            "exported": "by hand",
        },
    )
    checker.check_model(model)
    path = Path(__file__).with_name("tiny_policy.onnx")
    path.write_bytes(model.SerializeToString())


if __name__ == "__main__":
    main()
