import math
from types import SimpleNamespace

import pytest
import torch

from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg


def test_contact_strength_uses_each_environments_applied_total_mass():
    task = Go2Trot.__new__(Go2Trot)
    task.feet_indices = torch.arange(4)
    task.contact_forces = torch.zeros(2, 4, 3)
    task.contact_forces[:, :, 2] = 98.1
    task._backend = SimpleNamespace(link_mass=torch.tensor([[5.0, 5.0], [10.0, 10.0]]))

    strength = task._foot_contact_strength()

    torch.testing.assert_close(strength[0], torch.ones(4))
    torch.testing.assert_close(strength[1], torch.full((4,), 0.5))


@pytest.mark.parametrize(
    "targets, expected",
    [([0.2, -0.2, 0.2], -0.16), ([0.4, 0.2, 0.0], -0.08), ([0.2, 0.2, 0.2], 0.0)],
    ids=["alternating", "constant rate", "constant target"],
)
def test_action_rate_sums_one_step_and_normalized_two_step_costs(targets, expected):
    task = Go2Trot.__new__(Go2Trot)
    task.dof_pos_history = torch.tensor([[q for q in targets for _ in range(12)]])

    assert task._reward_action_rate().item() == pytest.approx(expected)


def test_reference_reward_tracks_actuated_joints_with_symmetric_error(monkeypatch):
    task = Go2Trot.__new__(Go2Trot)
    task.cfg = Go2TrotCfg()
    # A passive joint and permuted actuators expose wrong joint routing.
    task.actuated_dof_indices = torch.tensor([2, 0])
    task.default_dof_pos = torch.tensor([[0.4, 10.0, -0.6]])
    monkeypatch.setattr(Go2Trot, "gait_reference", torch.tensor([[0.2, -0.1]]))
    task.scales = {"dof_pos": torch.tensor([2.0, 1.0, 0.5])}
    on_reference = torch.tensor([[0.3, -99.0, -0.4]])

    task.dof_pos = on_reference
    assert task._reward_reference_traj().item() == pytest.approx(1.0)
    for sign in (-1, 1):
        task.dof_pos = on_reference + sign * torch.tensor([[1.0, 0.0, 0.25]])
        half_scale_error = math.exp(-0.25 / task.cfg.reward_settings.tracking_sigma)
        assert task._reward_reference_traj().item() == pytest.approx(
            half_scale_error - 0.1
        )
