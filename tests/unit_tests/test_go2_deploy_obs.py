"""Current deployment utilities, independent of the Unitree SDK/DDS stack.

Deployment keeps every target within the joint limits. Simulation limits only
the torque, so the two agree while the limits are inactive.
"""

import math
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import torch

from go2_deploy.deploy_config import DeployConfig
from go2_deploy.utility import deploy_utility
from gym import GYM_ROOT_DIR
from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg
from gym.utils.helpers import class_to_dict
from gym.utils.legged_eval_metrics import actuated_position_target
from gym.utils.task_registry import select_backend, task_registry

SDK_JOINT_NAMES = [
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
]
SDK_IN_QGYM_ORDER = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]


def _controller(cfg=None):
    if cfg is None:
        cfg = DeployConfig()
    return SimpleNamespace(
        cfg=cfg,
        obs_vec_size=sum(cfg.obs_sizes[name] for name in cfg.obs_vector),
        last_command=torch.tensor([0.5, -0.25, 0.75]),
        last_action=torch.zeros(2, 12),
        phase=0.4,
        phase_frequency=3.0,
    )


def _message():
    return SimpleNamespace(
        motor_state=[
            SimpleNamespace(q=float(i), dq=-2.0 * i, ddq=3.0 * i) for i in range(12)
        ],
        imu_state=SimpleNamespace(
            quaternion=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
            gyroscope=[0.1, -0.2, 0.3],
        ),
    )


def test_joint_mapping_for_positions_velocities_and_accelerations():
    controller, message = _controller(), _message()
    expected = torch.tensor(SDK_IN_QGYM_ORDER, dtype=torch.float)
    torch.testing.assert_close(
        deploy_utility._get_obs_dof_pos_obs(controller, message),
        expected - torch.tensor([0.0, 0.96, -1.36] * 4),
    )
    torch.testing.assert_close(
        deploy_utility._get_obs_dof_vel(controller, message), -2 * expected
    )
    torch.testing.assert_close(
        deploy_utility._get_obs_dof_accel(controller, message), 3 * expected
    )
    canonical = torch.arange(12)
    sdk = canonical[deploy_utility.QGYM_TO_UNITREE_JOINT_IDX]
    assert sdk.tolist() == SDK_IN_QGYM_ORDER
    assert torch.equal(sdk[deploy_utility.UNITREE_TO_QGYM_JOINT_IDX], canonical)


def test_wxyz_quaternion_projects_gravity_but_gyro_is_already_body_local():
    controller, message = _controller(), _message()
    # A positive quarter-turn about X maps world-down to body negative Y.
    torch.testing.assert_close(
        deploy_utility._get_obs_projected_gravity(controller, message),
        torch.tensor([0.0, -1.0, 0.0]),
        atol=2e-7,
        rtol=0,
    )
    torch.testing.assert_close(
        deploy_utility._get_obs_base_ang_vel(controller, message),
        torch.tensor([0.1, -0.2, 0.3]),
    )


def test_observation_dispatch_preserves_configured_order_sizes_and_scaling():
    cfg = DeployConfig()
    cfg.obs_vector = [
        "phase_frequency",
        "dof_vel",
        "base_ang_vel",
        "dof_pos_target",
        "commands",
        "projected_gravity",
        "dof_pos_obs",
        "dof_accel",
        "phase_obs",
    ]
    cfg.DeployScaling = SimpleNamespace(
        phase_frequency=4.0,
        dof_vel=2.0,
        base_ang_vel=0.5,
        dof_pos_target=0.25,
        commands=[2.0, 4.0, 8.0],
        projected_gravity=2.0,
        dof_pos_obs=list(range(1, 13)),
        dof_accel=3.0,
        phase_obs=2.0,
    )
    controller = _controller(cfg)
    controller.last_action[0] = torch.linspace(-0.1, 0.1, 12)
    ordered = torch.tensor(SDK_IN_QGYM_ORDER, dtype=torch.float)
    expected = torch.cat(
        (
            torch.tensor([controller.phase_frequency / 4]),
            -ordered,
            torch.tensor([0.2, -0.4, 0.6]),
            controller.last_action[0] / 0.25,
            torch.tensor([0.25, -0.0625, 0.09375]),
            torch.tensor([0.0, -0.5, 0.0]),
            (ordered - cfg.default_dof_pos) / torch.arange(1, 13),
            ordered,
            torch.tensor([math.sin(0.4), math.cos(0.4)]) / 2,
        )
    )

    actual = deploy_utility.lowstate_to_obs(controller, _message())

    assert actual.shape == (controller.obs_vec_size,)
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)


def test_actions_are_offsets_from_the_default_posture_at_any_phase():
    controller = _controller()
    action = torch.linspace(-0.2, 0.2, 12)

    target = deploy_utility.action_to_target_pos(controller, action)

    torch.testing.assert_close(target, action + torch.tensor([0.0, 0.96, -1.36] * 4))
    torch.testing.assert_close(
        deploy_utility.target_pos_to_action(controller, target), action
    )
    controller.phase += math.pi
    torch.testing.assert_close(
        deploy_utility.action_to_target_pos(controller, action), target
    )


def test_intermediate_mode_holds_the_measured_pose():
    hold = textwrap.dedent("""
        import sys
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        for name in (
            "", ".core", ".core.channel", ".idl", ".idl.unitree_go",
            ".idl.unitree_go.msg", ".idl.unitree_go.msg.dds_", ".go2", ".go2.sport",
            ".go2.sport.sport_client", ".comm", ".comm.motion_switcher",
            ".comm.motion_switcher.motion_switcher_client", ".utils", ".utils.crc",
            ".utils.future", ".utils.timerfd",
        ):
            sys.modules["unitree_sdk2py" + name] = MagicMock()

        import torch
        from go2_deploy.deploy_config import DeployConfig
        from go2_deploy.main_controller import MainController
        from go2_deploy.state import State
        from go2_deploy.utility import deploy_utility

        measured = torch.tensor([0.1, 0.8, -1.5] * 4)
        robot = MainController.__new__(MainController)
        robot.cfg = DeployConfig()
        robot._state = State.RECOVERY
        robot.last_lowstate_msg = SimpleNamespace(
            motor_state=[SimpleNamespace(q=angle.item()) for angle in measured]
        )
        robot.motion_switcher_client = MagicMock()
        robot.motion_switcher_client.CheckMode.return_value = (0, {"name": ""})
        robot.lowcmd_thread = MagicMock()

        robot.switch_to_intermediate()

        target = deploy_utility.action_to_target_pos(robot, robot._act(None))
        torch.testing.assert_close(target, measured)
    """)
    result = subprocess.run(
        [sys.executable, "-c", hold], cwd=GYM_ROOT_DIR, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_existing_lowcmd_receives_permuted_bounded_targets_and_scaled_gains():
    controller = _controller()
    # Different limits per joint expose clipping in the wrong joint order.
    controller.cfg.lower_joint_limit = torch.linspace(-1.2, -0.1, 12)
    controller.cfg.upper_joint_limit = torch.linspace(0.1, 1.2, 12)
    controller.default_lowcmd = SimpleNamespace(
        motor_cmd=[SimpleNamespace(q=0.0, kp=0.0, kd=0.0) for _ in range(20)]
    )
    canonical_target = torch.arange(12, dtype=torch.float) - 6
    action = canonical_target - controller.cfg.default_dof_pos

    command = deploy_utility.action_to_lowcmd(
        controller, action, kp_mult=0.5, kd_mult=0.25
    )

    expected = canonical_target.clamp(
        controller.cfg.lower_joint_limit, controller.cfg.upper_joint_limit
    )[SDK_IN_QGYM_ORDER]
    assert command is controller.default_lowcmd
    torch.testing.assert_close(
        torch.tensor([motor.q for motor in command.motor_cmd[:12]]), expected
    )
    assert all(motor.kp == controller.cfg.kp * 0.5 for motor in command.motor_cmd[:12])
    assert all(motor.kd == controller.cfg.kd * 0.25 for motor in command.motor_cmd[:12])
    assert all(motor.q == 0.0 for motor in command.motor_cmd[12:])


def test_deploy_observations_and_targets_match_the_cpu_task():
    cfg = Go2TrotCfg()
    cfg.seed = 7
    cfg.env.num_envs = 1
    cfg.push_robots.toggle = False
    cfg.domain_randomization.startup.contact_friction_range = None
    cfg.domain_randomization.startup.link_mass_scale_range = None
    cfg.domain_randomization.episode.scale_ranges = {}
    cfg.init_state.pos = [0.0, 0.0, 3.0]
    cfg.init_state.reset_mode = "reset_to_basic"
    task_registry.convert_frequencies_to_params(cfg, Go2TrotRunnerCfg())
    backend = select_backend("mujoco")
    try:
        env = Go2Trot(cfg, "cpu", True, backend)
        env.root_states[:, 3:7] = torch.tensor([0.2, -0.3, 0.4, math.sqrt(0.71)])
        env.root_states[:, 10:13] = torch.tensor([0.7, -0.4, 0.2])
        backend.reset_state(torch.ones(1, dtype=torch.bool))
        env.phase_frequency[:] = DeployConfig.phase_frequency
        deploy_cfg = DeployConfig()
        assert deploy_cfg.obs_vector == Go2TrotRunnerCfg.actor.obs
        deploy_cfg.DeployScaling = SimpleNamespace(**class_to_dict(cfg.scaling))
        controller = _controller(deploy_cfg)
        # Resolve this independent inverse mapping by joint names, so a wrong
        # deployment permutation cannot cancel out in message synthesis.
        sdk_indices = [list(env.dof_names).index(name) for name in SDK_JOINT_NAMES]

        for _ in range(3):
            env.dof_pos_target[:] = torch.tensor([0.01, -0.02, 0.03] * 4)
            env.step()
            controller.last_command = env.commands[0].clone()
            controller.phase = env.phase[0].item()
            controller.phase_frequency = env.phase_frequency[0].item()
            controller.last_action[0] = env.dof_pos_target[0]
            message = SimpleNamespace(
                motor_state=[
                    SimpleNamespace(
                        q=env.dof_pos[0, index].item(),
                        dq=env.dof_vel[0, index].item(),
                        ddq=0.0,
                    )
                    for index in sdk_indices
                ],
                imu_state=SimpleNamespace(
                    quaternion=env.base_quat[0, [3, 0, 1, 2]].tolist(),
                    # Native free-joint angular qvel is body-local, as is an IMU
                    # gyro. Public root angular velocity is world-frame.
                    gyroscope=backend._datas[0].qvel[3:6].tolist(),
                ),
            )

            actual = deploy_utility.lowstate_to_obs(controller, message)
            expected = env.get_states(deploy_cfg.obs_vector)[0]

            assert actual.shape == expected.shape == (48,)
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
            torch.testing.assert_close(
                deploy_utility.action_to_target_pos(controller, env.dof_pos_target[0]),
                actuated_position_target(env)[0],
            )
    finally:
        backend.close()
