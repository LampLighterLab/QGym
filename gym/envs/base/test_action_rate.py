import pytest
import torch

from gym.envs.base.fixed_robot import FixedRobot
from gym.envs.base.legged_robot import LeggedRobot


@pytest.mark.parametrize("task_class", [LeggedRobot, FixedRobot])
def test_action_rate_penalizes_alternating_targets(task_class):
    task = task_class.__new__(task_class)
    task.num_actuators = 2
    # History is [q(t), q(t-1), q(t-2)]. The first world alternates, so
    # q(t) == q(t-2) must not hide the change since the previous target.
    # The second holds its latest target, so an older change costs nothing.
    task.dof_pos_history = torch.tensor(
        [[0.2, 0.2, -0.2, -0.2, 0.2, 0.2], [0.2, 0.2, 0.2, 0.2, -0.2, -0.2]]
    )
    torch.testing.assert_close(task._reward_action_rate(), torch.tensor([-0.16, 0.0]))
