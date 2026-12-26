"""The replay ring returns its newest rows in collection order."""

import torch
from tensordict import TensorDict

from learning.storage import ReplayBuffer


def test_latest_rows_follow_the_write_position_across_wraparound():
    envs, rows = 2, 5
    storage = ReplayBuffer()
    transition = TensorDict({"step": torch.zeros(envs)}, batch_size=envs)
    storage.initialize(transition, envs, max_storage=envs * rows)
    for step in range(2 * rows + 1):
        transition["step"] = torch.full((envs,), float(step))
        storage.add_transitions(transition)
        size = min(step + 1, 3)
        expected = torch.arange(step + 1 - size, step + 1, dtype=torch.float32)
        torch.testing.assert_close(
            storage.get_latest(size)["step"], expected[:, None].expand(-1, envs)
        )
