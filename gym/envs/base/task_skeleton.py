import torch
import sys
import numpy as np
from gym.utils.helpers import class_to_dict


class NamedQuantities:
    """Attributes read and written by name, divided or multiplied by their scale."""

    def get_states(self, obs_list):
        return torch.cat([self.get_state(obs) for obs in obs_list], dim=-1)

    def get_state(self, name):
        if name in self.scales.keys():
            return getattr(self, name) / self.scales[name]
        else:
            return getattr(self, name)

    def set_states(self, state_list, values):
        idx = 0
        for state in state_list:
            state_dim = getattr(self, state).shape[1]
            self.set_state(state, values[:, idx : idx + state_dim])
            idx += state_dim
        assert idx == values.shape[1], "Actions don't equal tensor shapes"

    def set_state(self, name, value):
        try:
            if name in self.scales.keys():
                setattr(self, name, value * self.scales[name])
            else:
                setattr(self, name, value)
        except AttributeError:
            print("Value for " + name + " does not match tensor shape")


class TaskSkeleton(NamedQuantities):
    def __init__(self, num_envs=1, device="cpu"):
        self.num_envs = num_envs
        self.device = device

        self.to_be_reset = torch.ones(num_envs, device=device, dtype=torch.bool)
        self.terminated = torch.ones(num_envs, device=device, dtype=torch.bool)
        self.episode_length_buf = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.timed_out = torch.zeros(num_envs, device=device, dtype=torch.bool)

        return None

    def _reset_idx(self, reset_mask):
        """Reset selected robots"""
        raise NotImplementedError

    def reset(self):
        """Reset all robots"""
        self.to_be_reset.fill_(True)
        self._reset_idx(self.to_be_reset)
        self.step()
        self.episode_length_buf[:] = 0

    def _reset_buffers(self):
        self.to_be_reset[:] = False
        self.terminated[:] = False
        self.timed_out[:] = False

    def _check_terminations_and_timeouts(self):
        """Check if environments need to be reset"""
        contact_forces = self.contact_forces[:, self.termination_contact_indices, :]
        self.terminated |= torch.any(torch.norm(contact_forces, dim=-1) > 1.0, dim=1)
        self.timed_out = self.episode_length_buf >= self.max_episode_length
        # self.to_be_reset = self.timed_out | self.terminated

    def step(self, actions):
        raise NotImplementedError

    def check_exit(self):
        if self.exit:
            sys.exit()

    def _parse_cfg(self, cfg=None):
        self.dt = self.cfg.control.ctrl_dt
        self.scales = class_to_dict(self.cfg.scaling, self.device)
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)
