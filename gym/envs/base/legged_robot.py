import numpy as np
import torch

from gym.envs.base.base_task import BaseTask
from gym.utils import masked_update, random_sample
from gym.utils.sampling import torch_rand_float
from gym.utils.helpers import class_to_dict
from gym.utils.torch_quat import (
    quat_from_euler_xyz,
    quat_rotate_inverse,
    to_torch,
)


class LeggedRobot(BaseTask):
    robot_inputs = BaseTask.robot_inputs + ["base_quat", "base_ang_vel", "commands"]
    robot_constants = BaseTask.robot_constants + ["gravity_vec"]

    @property
    def projected_gravity(self):
        return quat_rotate_inverse(self.base_quat, self.gravity_vec)

    def _post_physics_step(self):
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(
            self.base_quat, self.root_states[:, 7:10]
        )
        self.base_ang_vel[:] = quat_rotate_inverse(
            self.base_quat, self.root_states[:, 10:13]
        )

    def randomize_commands_and_pushes(self):
        resampling_interval = int(self.cfg.commands.resampling_time / self.dt)
        self._resample_commands(self.episode_length_buf % resampling_interval == 0)

        if self.cfg.push_robots.toggle:
            if self.common_step_counter % self.cfg.push_interval == 0:
                self._push_robots()

    def _resample_commands(self, command_mask):
        """Randomly sample commands for selected environments."""
        candidate = torch.empty_like(self.commands)
        candidate[:, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_x"][1],
            (self.num_envs, 1),
            device=self.device,
        ).squeeze(1)
        candidate[:, 1] = torch_rand_float(
            -self.command_ranges["lin_vel_y"],
            self.command_ranges["lin_vel_y"],
            (self.num_envs, 1),
            device=self.device,
        ).squeeze(1)
        max_yaw_vel = self.command_ranges["yaw_vel"]
        candidate[:, 2] = torch_rand_float(
            -max_yaw_vel,
            max_yaw_vel,
            (self.num_envs, 1),
            device=self.device,
        ).squeeze(1)

        # set small commands to zero
        small_commands = torch.norm(candidate[:, :2], dim=1) <= 0.2
        candidate[:, :2].masked_fill_(small_commands.unsqueeze(1), 0.0)
        masked_update(self.commands, candidate, command_mask)

    def _push_robots(self):
        """Random pushes the robots. Emulates an impulse by setting a
        randomized base velocity.
        """
        max_vel = self.cfg.push_robots.max_push_vel_xy
        box_dims = (
            torch.tensor(self.cfg.push_robots.push_box_dims, device=self.device) / 2.0
        )
        r_vec = torch.cat(
            (
                torch_rand_float(
                    -box_dims[0],
                    box_dims[0],
                    (self.num_envs, 1),
                    device=self.device,
                ),
                torch_rand_float(
                    -box_dims[1],
                    box_dims[1],
                    (self.num_envs, 1),
                    device=self.device,
                ),
                torch_rand_float(
                    -box_dims[2],
                    box_dims[2],
                    (self.num_envs, 1),
                    device=self.device,
                ),
            ),
            dim=1,
        )
        vel_vec = torch_rand_float(
            -max_vel, max_vel, (self.num_envs, 3), device=self.device
        )
        vel_vec[:, 2] = 0  # no z velocity
        self.root_states[:, 7:10] += vel_vec
        self.root_states[:, 10:13] += torch.cross(r_vec, vel_vec, dim=1)
        self._backend.set_all_root_states()

    def _reset_idx(self, reset_mask):
        super()._reset_idx(reset_mask)
        self._refresh_base_velocities(reset_mask)
        self._resample_commands(reset_mask)
        masked_update(self.dof_pos_target, self.default_dof_pos, reset_mask)
        masked_update(
            self.dof_pos_history,
            self.dof_pos_target.tile(1, 3),
            reset_mask,
        )

    def _refresh_base_velocities(self, reset_mask):
        masked_update(
            self.base_lin_vel,
            quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10]),
            reset_mask,
        )
        masked_update(
            self.base_ang_vel,
            quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13]),
            reset_mask,
        )

    def reset_to_basic(self, reset_mask):
        super().reset_to_basic(reset_mask)
        self._reset_base(self.base_init_state.repeat(self.num_envs, 1), reset_mask)

    def reset_to_range(self, reset_mask):
        super().reset_to_range(reset_mask)
        random_com_pos = random_sample(
            self.num_envs,
            self.root_pos_range[:, 0],
            self.root_pos_range[:, 1],
            device=self.device,
        )
        orientation = quat_from_euler_xyz(
            random_com_pos[:, 3],
            random_com_pos[:, 4],
            random_com_pos[:, 5],
        )
        velocity = random_sample(
            self.num_envs,
            self.root_vel_range[:, 0],
            self.root_vel_range[:, 1],
            device=self.device,
        )
        self._reset_base(
            torch.cat((random_com_pos[:, 0:3], orientation, velocity), 1), reset_mask
        )

    def _reset_base(self, root_states, reset_mask):
        root_states[:, :3] += self.env_origins
        masked_update(self.root_states, root_states, reset_mask)

    def _parse_cfg(self, cfg):
        super()._parse_cfg(cfg)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        self.cfg.push_interval = np.ceil(self.cfg.push_robots.interval_s / self.dt)

    def _initialize_sim(self):
        mesh_type = self.cfg.terrain.mesh_type
        if mesh_type not in (None, "plane"):
            raise ValueError(
                "supported backends currently require flat terrain "
                f"(mesh_type None or 'plane'), got {mesh_type!r}"
            )
        super()._initialize_sim()
        self.feet_indices = torch.tensor(
            self.robot_layout.body_group_indices("feet"),
            dtype=torch.long,
            device=self.device,
        )
        self.base_init_state = to_torch(
            self.cfg.init_state.pos
            + self.cfg.init_state.rot
            + self.cfg.init_state.lin_vel
            + self.cfg.init_state.ang_vel,
            device=self.device,
        )

    def _init_buffers(self):
        super()._init_buffers()
        self.base_quat = self.root_states[:, 3:7]
        self.base_height = self.root_states[:, 2:3]
        self.base_lin_vel = quat_rotate_inverse(
            self.base_quat, self.root_states[:, 7:10]
        )
        self.base_ang_vel = quat_rotate_inverse(
            self.base_quat, self.root_states[:, 10:13]
        )
        self._rigid_body_state = self._backend.rigid_body_states
        rbs = self._rigid_body_state.view(self.num_envs, self.num_bodies, 13)
        self._rigid_body_pos = rbs[..., 0:3]
        self._rigid_body_quat = rbs[..., 3:7]
        self._rigid_body_lin_vel = rbs[..., 7:10]
        self._rigid_body_ang_vel = rbs[..., 10:13]

        self.gravity_vec = to_torch([0.0, 0.0, -1.0], device=self.device).repeat(
            (self.num_envs, 1)
        )
        self.commands = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device
        )

    def initialize_ranges_for_initial_conditions(self):
        super().initialize_ranges_for_initial_conditions()
        self.root_pos_range = to_torch(
            self.cfg.init_state.root_pos_range, device=self.device
        )
        self.root_vel_range = to_torch(
            self.cfg.init_state.root_vel_range, device=self.device
        )

    def _reward_lin_vel_z(self):
        """Penalize z axis base linear velocity"""
        return -torch.square(self.base_lin_vel[:, 2])

    def _reward_ang_vel_xy(self):
        """Penalize xy axes base angular velocity"""
        return -torch.mean(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        """Penalize non flat base orientation"""
        return -torch.mean(torch.square(self.projected_gravity[:, :2]), dim=1)

    def _reward_base_height(self):
        """Penalize base height away from target"""
        target = self.cfg.reward_settings.base_height_target
        return -torch.square(self.root_states[:, 2] - target)

    def _reward_tracking_lin_vel(self):
        """Tracking of linear velocity commands (xy axes)"""
        error = torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2])
        error = torch.exp(-error / self.cfg.reward_settings.tracking_sigma)
        return torch.mean(error, dim=1)

    def _reward_tracking_ang_vel(self):
        """Tracking of angular velocity commands (yaw)"""
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / self.cfg.reward_settings.tracking_sigma)

    def _reward_feet_contact_forces(self):
        """penalize high contact forces"""
        return -torch.mean(
            (
                torch.norm(self.contact_forces[:, self.feet_indices, :], dim=-1)
                - self.cfg.reward_settings.max_contact_force
            ).clip(min=0.0),
            dim=1,
        )
