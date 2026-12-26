from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2trot import Go2Trot


@pytest.mark.parametrize("task_class", [Go2, Go2Trot])
def test_yaw_tracking_squares_the_velocity_error_once(task_class):
    task = task_class.__new__(task_class)
    task.cfg = SimpleNamespace(reward_settings=SimpleNamespace(tracking_sigma=0.25))
    task.commands = torch.zeros(3, 3)
    task.base_ang_vel = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, -1]])
    # exp(-(error / 2.5)^2 / 0.25)
    expected = torch.exp(torch.tensor([0.0, -0.16, -0.64]))
    torch.testing.assert_close(task._reward_tracking_ang_vel(), expected)
