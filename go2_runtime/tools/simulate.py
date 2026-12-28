"""Stand-in Go2 with real physics, built from Unitree's simulator and Python SDK.

Run go2d against it on this machine: `build/go2d lo -d 1`.
Setup is in docs/development.md.
"""

import argparse
import json
import os
import struct
import sys
import time

import mujoco
import numpy as np
from unitree_sdk2py.core import channel
from unitree_sdk2py.idl.unitree_api.msg.dds_ import (
    Request_,
    Response_,
    ResponseHeader_,
    ResponseStatus_,
)
from unitree_sdk2py.utils.crc import CRC

BUTTONS = {"A": 1, "B": 2, "X": 4, "Y": 8}
PRESS_SECONDS = 0.2
STEP_SECONDS = 0.002
FOLDED = [0, 1.36, -2.65, 0, 1.36, -2.65, -0.2, 1.36, -2.65, 0.2, 1.36, -2.65]


def parse_press(text):
    button, second = text.split("@")
    return BUTTONS[button], float(second)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("unitree_mujoco", help="checkout of unitree_mujoco")
    parser.add_argument("--domain", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=14)
    parser.add_argument(
        "--press",
        nargs="*",
        type=parse_press,
        default=[parse_press("A@4"), parse_press("B@9")],
        help="remote buttons, e.g. A@4 B@9",
    )
    parser.add_argument(
        "--sticks",
        nargs=3,
        type=float,
        default=[0, 0, 0],
        metavar=("FORWARD", "LEFT", "TURN"),
        help="stick positions from -1 to 1, used while walking",
    )
    return parser.parse_args()


def set_sticks(remote, forward, left, turn):
    for offset, value in {4: -left, 8: -turn, 20: forward}.items():
        remote[offset : offset + 4] = struct.pack("<f", value)


def heading(data):
    w, x, y, z = data.qpos[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def flat_model(scene):
    """Unitree's scene without the stairs right in front of the robot."""
    spec = mujoco.MjSpec.from_file(scene)
    for geom in spec.worldbody.geoms:
        if geom.type != mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    return spec.compile()


def make_robot(model, data):
    from unitree_sdk2py_bridge import UnitreeSdk2Bridge

    class Go2(UnitreeSdk2Bridge):
        def __init__(self):
            self.released = False
            self.commands = self.bad_checksums = 0
            self.last_command = None
            self.worst_gap = 0.0
            self.crc = CRC()
            super().__init__(model, data)

        def LowCmdHandler(self, msg):
            if not self.released:
                return
            now = time.monotonic()
            if self.last_command:
                self.worst_gap = max(self.worst_gap, now - self.last_command)
            self.last_command = now
            self.commands += 1
            if self.commands % 25 == 0:
                self.bad_checksums += self.crc.Crc(msg) != msg.crc
            super().LowCmdHandler(msg)

    return Go2()


def serve(name, answer):
    publisher = channel.ChannelPublisher(f"rt/api/{name}/response", Response_)
    publisher.Init()

    def respond(request):
        identity = request.header.identity
        data = json.dumps(answer(identity.api_id, json.loads(request.parameter)))
        header = ResponseHeader_(identity, ResponseStatus_(0))
        publisher.Write(Response_(header, data, []))

    subscriber = channel.ChannelSubscriber(f"rt/api/{name}/request", Request_)
    subscriber.Init(respond, 10)
    return publisher, subscriber


def serve_unitree_services(robot):
    services = {"basic_service": 0, "vui_service": 0, "chat_go": 0}

    def motion_switcher(api, _):
        if api == 1003:
            robot.released = True
        return {"form": "0", "name": "" if robot.released else "mcf"}

    def robot_state(api, parameter):
        if api == 1001:
            services[parameter["name"]] = 1 - parameter["switch"]
            return {"status": services[parameter["name"]]}
        return [{"name": n, "status": s, "protect": 0} for n, s in services.items()]

    return (
        serve("motion_switcher", motion_switcher),
        serve("robot_state", robot_state),
        services,
    )


def main():
    args = parse_args()
    root = os.path.abspath(args.unitree_mujoco)
    sys.path.insert(0, os.path.join(root, "simulate_python"))
    channel.ChannelConfigHasInterface = channel.ChannelConfigHasInterface.replace(
        "<Verbosity>config</Verbosity>", "<Verbosity>none</Verbosity>"
    )
    channel.ChannelFactoryInitialize(args.domain, "lo")

    model = flat_model(f"{root}/unitree_robots/go2/scene.xml")
    model.opt.timestep = STEP_SECONDS
    data = mujoco.MjData(model)
    data.qpos[2] = 0.12
    for motor, angle in enumerate(FOLDED):
        data.qpos[model.jnt_qposadr[model.actuator_trnid[motor][0]]] = angle
    mujoco.mj_forward(model, data)

    robot = make_robot(model, data)
    set_sticks(robot.low_state.wireless_remote, *args.sticks)
    *_channels, services = serve_unitree_services(robot)

    start = next_step = time.monotonic()
    next_report = 1.0
    travelled = np.zeros(3)  # forward, left, turned left
    while (now := time.monotonic() - start) < args.seconds:
        robot.low_state.wireless_remote[3] = sum(
            button for button, t in args.press if t < now < t + PRESS_SECONDS
        )
        mujoco.mj_step(model, data)
        cos, sin = np.cos(heading(data)), np.sin(heading(data))
        x, y = data.qvel[:2]
        velocity = np.array([cos * x + sin * y, cos * y - sin * x, data.qvel[5]])
        travelled += velocity * STEP_SECONDS
        if now > next_report:
            next_report += 1.0
            upright = 1 - 2 * (data.qpos[4] ** 2 + data.qpos[5] ** 2)
            print(
                f"{now:4.0f} s  height {data.qpos[2]:.2f} m  upright {upright:.2f}  "
                f"max torque {abs(data.ctrl).max():4.1f} Nm  "
                f"moved {travelled[0]:5.2f} {travelled[1]:5.2f} m, "
                f"{travelled[2]:5.2f} rad",
                flush=True,
            )
            travelled[:] = 0
        next_step += STEP_SECONDS
        time.sleep(max(0.0, next_step - time.monotonic()))

    print(
        f"{robot.commands} commands, worst gap {robot.worst_gap * 1000:.1f} ms, "
        f"{robot.bad_checksums} bad checksums, services off: "
        f"{[name for name, status in services.items() if status]}",
        flush=True,
    )
    os._exit(0)  # the SDK's threads never stop on their own


if __name__ == "__main__":
    main()
