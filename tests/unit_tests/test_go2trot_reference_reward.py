"""The trot reference shapes the reward and never drives the joints."""

import pytest
import torch

from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg
from gym.utils.task_registry import select_backend, task_registry


@pytest.fixture
def task():
    cfg = Go2TrotCfg()
    cfg.seed = 123
    cfg.env.num_envs = 2
    cfg.push_robots.toggle = False
    apply_domain_randomization_override(cfg, "off")
    task_registry.convert_frequencies_to_params(cfg, Go2TrotRunnerCfg())
    backend = select_backend("mujoco")
    try:
        yield Go2Trot(cfg, "cpu", True, backend)
    finally:
        backend.close()


def test_phase_does_not_drive_torques_and_only_torques_are_limited(task):
    task.dof_pos[:] = task.default_dof_pos
    task.dof_vel.zero_()
    task.phase[:, 0] = torch.tensor([torch.pi / 2, 3 * torch.pi / 2])
    task._update_gait_reference()
    assert not torch.allclose(task.gait_reference[0], task.gait_reference[1])

    task.dof_pos_target.zero_()
    torch.testing.assert_close(task._compute_torques(), torch.zeros_like(task.torques))

    task.dof_pos_target.fill_(100.0)
    torch.testing.assert_close(
        task._compute_torques(), task.actuated_torque_limits.expand_as(task.torques)
    )


def test_reference_follows_the_phase_after_the_step(task):
    task.phase.zero_()
    task.phase_frequency.fill_(2.0)

    task.step()

    swing = torch.sin(torch.tensor(2 * torch.pi * 2 * task.dt))
    amplitudes = torch.tensor(
        [0, -0.15, 0.3, 0, 0.15, -0.3, 0, 0.15, -0.3, 0, -0.15, 0.3]
    )
    torch.testing.assert_close(
        task.gait_reference, (amplitudes * swing).expand(2, -1), atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(task.phase_obs[:, 0:1], task.phase.sin())
