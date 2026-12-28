import numpy as np
import torch

from gym.envs.base.domain_randomization import DomainRandomizer
from gym.envs.base.task_skeleton import TaskSkeleton
from gym.utils import masked_update, random_sample
from gym.utils.torch_quat import to_torch


class BaseTask(TaskSkeleton):
    robot_inputs = ["dof_pos", "dof_vel"]
    robot_state = ["dof_pos_target"]
    robot_constants = ["cfg", "dt", "scales", "default_dof_pos"]

    def __init__(self, cfg, device, headless, backend):
        self.cfg = cfg
        self._backend = backend
        self.headless = headless
        self.num_actuators = cfg.env.num_actuators
        self.exit = False

        # optimization flags for pytorch JIT
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        super().__init__(num_envs=cfg.env.num_envs, device=device)
        self._parse_cfg(cfg)
        # Compile and validate the DR contract before backend setup.  This is
        # especially important for VSim, whose process-wide singleton should
        # not be created for an invalid configuration.
        self.domain_randomizer = DomainRandomizer(cfg, backend, device)
        reset_mode = cfg.init_state.reset_mode
        self._reset_state = getattr(self, reset_mode, None)
        if not callable(self._reset_state):
            raise NameError(f"Unknown default setup: {reset_mode}")

        if not headless:
            backend.set_camera(cfg.viewer.pos, cfg.viewer.lookat)

        self._initialize_sim()
        self._init_buffers()
        self.robot_start = {
            name: getattr(self, name)[:1].cpu().clone() for name in self.robot_state
        }
        self.domain_randomizer.bind_link_masses()
        self.domain_randomizer.randomize_startup(
            torch.arange(self.num_envs, device=self.device)
        )
        self.reset()

    @property
    def dof_pos_obs(self):
        return self.dof_pos - self.default_dof_pos

    def step(self):
        self._reset_buffers()
        self._pre_decimation_step()
        # * step physics and render each frame
        self._render()
        for _ in range(self.cfg.control.decimation):
            self._pre_compute_torques()
            self.torques = self._compute_torques()
            if self.cfg.asset.disable_motors:
                self.torques[:] = 0.0
            self._step_backend()
            self._post_physics_step()

        self._update_counters()
        self._update_target_history()
        self._post_decimation_step()
        self._check_terminations_and_timeouts()

    def randomize_commands_and_pushes(self):
        pass

    def _pre_decimation_step(self):
        pass

    def _pre_compute_torques(self):
        pass

    def _post_physics_step(self):
        pass

    def _post_decimation_step(self):
        pass

    def _compute_torques(self):
        pos = self.dof_pos.index_select(1, self.actuated_dof_indices)
        vel = self.dof_vel.index_select(1, self.actuated_dof_indices)
        default_pos = self.default_dof_pos.index_select(1, self.actuated_dof_indices)
        torques = (
            self.p_gains * (self.dof_pos_target + default_pos - pos)
            + self.d_gains * (self.dof_vel_target - vel)
            + self.tau_ff
        )
        torques = torch.clip(
            torques, -self.actuated_torque_limits, self.actuated_torque_limits
        )
        return torques.view(self.torques.shape)

    def _step_backend(self):
        if self.num_actuators == self.num_dof:
            self._backend.step(self.torques)
            return
        torques_full_dof = torch.zeros(self.num_envs, self.num_dof, device=self.device)
        torques_full_dof[:, self.actuated_dof_indices] = self.torques
        self._backend.step(torques_full_dof)

    def _update_counters(self):
        self.episode_length_buf += 1
        self.common_step_counter += 1

    def _update_target_history(self):
        self.dof_pos_history = self.dof_pos_history.roll(self.num_actuators)
        self.dof_pos_history[:, : self.num_actuators] = self.dof_pos_target

    def _render(self, sync_frame_time: bool = True) -> None:
        if not self.headless:
            self._backend.render(sync_frame_time)

    def _reset_idx(self, reset_mask):
        self._reset_system(reset_mask)
        self.dof_pos_target.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.dof_pos_history.masked_fill_(reset_mask.unsqueeze(1), 0.0)
        self.episode_length_buf.masked_fill_(reset_mask, 0)

    def _reset_system(self, reset_mask):
        """Reset selected environments."""
        self.domain_randomizer.randomize_episode(reset_mask)
        self._reset_state(reset_mask)
        self._backend.reset_state(reset_mask)

    def reset_to_basic(self, reset_mask):
        """
        Reset to a single initial state
        """
        masked_update(self.dof_pos, self.default_dof_pos, reset_mask)
        self.dof_vel.masked_fill_(reset_mask.unsqueeze(1), 0.0)

    def reset_to_range(self, reset_mask):
        """
        Reset to a uniformly random distribution of states, sampled from a
        range for each state
        """
        for state, limits in (
            (self.dof_pos, self.dof_pos_range),
            (self.dof_vel, self.dof_vel_range),
        ):
            sample = random_sample(
                self.num_envs, limits[:, 0], limits[:, 1], device=self.device
            )
            masked_update(state, sample, reset_mask)

    def _initialize_sim(self):
        self._backend.setup(self.cfg, self.num_envs, self.device, task=self)
        self.num_dof = self._backend.num_dof
        self.num_bodies = self._backend.num_bodies
        self.dof_names = self._backend.dof_names
        self.penalised_contact_indices = self._backend.penalised_contact_indices
        self.termination_contact_indices = self._backend.termination_contact_indices

        self.robot_layout = self._backend.robot_layout
        self.actuated_dof_names = list(self.robot_layout.actuated_dof_names)
        self.actuated_dof_indices = torch.tensor(
            self.robot_layout.dof_indices(self.actuated_dof_names),
            dtype=torch.long,
            device=self.device,
        )
        if len(self.actuated_dof_names) != self.num_actuators:
            raise ValueError(
                f"cfg.env.num_actuators={self.num_actuators}, but layout defines "
                f"{len(self.actuated_dof_names)} actuated DOFs: "
                f"{self.actuated_dof_names}"
            )

    # Called by the backend during setup.
    def _process_dof_props(self, props, env_id):
        if env_id == 0:
            self.dof_pos_limits = torch.zeros(
                self.num_dof, 2, dtype=torch.float, device=self.device
            )
            self.dof_vel_limits = torch.zeros(
                self.num_dof, dtype=torch.float, device=self.device
            )
            self.torque_limits = torch.zeros(
                self.num_dof, dtype=torch.float, device=self.device
            )

            # props is a dictionary, instead of being an nd array.
            # Slice-assign to preserve the device/dtype of the pre-allocated
            # tensors — torch.from_numpy alone returns a CPU float64 tensor.
            self.dof_pos_limits[:, 0] = torch.from_numpy(props["lower"])
            self.dof_pos_limits[:, 1] = torch.from_numpy(props["upper"])
            self.dof_vel_limits[:] = torch.from_numpy(props["velocity"])
            self.torque_limits[:] = torch.from_numpy(props["effort"])
        return props

    # Called by the backend during setup.
    def _get_env_origins(self):
        self.env_origins = torch.zeros(self.num_envs, 3, device=self.device)
        num_cols = np.floor(np.sqrt(self.num_envs))
        num_rows = np.ceil(self.num_envs / num_cols)
        xx, yy = torch.meshgrid(
            torch.arange(num_rows), torch.arange(num_cols), indexing="ij"
        )
        spacing = self.cfg.env.env_spacing
        self.env_origins[:, 0] = spacing * xx.flatten()[: self.num_envs]
        self.env_origins[:, 1] = spacing * yy.flatten()[: self.num_envs]

    def _init_buffers(self):
        self.root_states = self._backend.root_states
        self.dof_state = self._backend.dof_state
        self.dof_pos = self._backend.dof_pos
        self.dof_vel = self._backend.dof_vel
        self.contact_forces = self._backend.contact_forces

        self.common_step_counter = 0
        for name in (
            "torques",
            "p_gains",
            "d_gains",
            "dof_pos_target",
            "dof_vel_target",
            "tau_ff",
        ):
            zeros = torch.zeros(
                self.num_envs, self.num_actuators, dtype=torch.float, device=self.device
            )
            setattr(self, name, zeros)
        self.dof_pos_history = torch.zeros(
            self.num_envs, self.num_actuators * 3, dtype=torch.float, device=self.device
        )
        self.actuated_torque_limits = self.torque_limits.index_select(
            0, self.actuated_dof_indices
        )

        self._init_default_posture()
        self._init_gains()
        self.domain_randomizer.bind_episode_targets(
            {"p_gains": self.p_gains, "d_gains": self.d_gains}
        )
        if self.cfg.init_state.reset_mode != "reset_to_basic":
            self.initialize_ranges_for_initial_conditions()

    def _init_default_posture(self):
        self.default_dof_pos = torch.zeros(
            self.num_dof, dtype=torch.float, device=self.device
        )
        for i, name in enumerate(self.dof_names):
            found = False
            for dof_name, angle in self.cfg.init_state.default_joint_angles.items():
                if dof_name in name:
                    self.default_dof_pos[i] = angle
                    found = True
            if not found:
                print(
                    f"Default dof pos of joint {name} was not defined, "
                    + "setting to zero"
                )
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

    def _init_gains(self):
        for actuator_index, name in enumerate(self.actuated_dof_names):
            matching_gains = [
                gain_name
                for gain_name in self.cfg.control.stiffness
                if gain_name in name
            ]
            if len(matching_gains) != 1:
                raise ValueError(
                    f"expected exactly one PD gain match for {name!r}, "
                    f"got {matching_gains}"
                )
            gain_name = matching_gains[0]
            self.p_gains[:, actuator_index] = self.cfg.control.stiffness[gain_name]
            self.d_gains[:, actuator_index] = self.cfg.control.damping[gain_name]

    def initialize_ranges_for_initial_conditions(self):
        self.dof_pos_range = self._joint_ranges(self.cfg.init_state.dof_pos_range)
        self.dof_vel_range = self._joint_ranges(self.cfg.init_state.dof_vel_range)

    def _joint_ranges(self, ranges):
        limits = torch.zeros(self.num_dof, 2, dtype=torch.float, device=self.device)
        for joint, values in ranges.items():
            for i, name in enumerate(self.dof_names):
                if joint in name:
                    limits[i, :] = to_torch(values, device=self.device)
        return limits

    def _sqrdexp(self, x, sigma=None):
        """shorthand helper for squared exponential"""
        if sigma is None:
            return torch.exp(-torch.square(x) / self.cfg.reward_settings.tracking_sigma)
        else:
            return torch.exp(-torch.square(x) / sigma)

    def _reward_torques(self):
        """Penalize torques"""
        return -torch.mean(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self):
        """Penalize dof velocities"""
        return -torch.mean(torch.square(self.dof_vel), dim=1)

    def _reward_action_rate(self):
        """Penalize consecutive target changes, including alternating jitter."""
        n = self.num_actuators
        error = torch.square(
            self.dof_pos_history[:, :n] - self.dof_pos_history[:, n : 2 * n]
        )
        return -torch.mean(error, dim=1)

    def _reward_action_rate2(self):
        """Penalize changes in actions"""
        n = self.num_actuators
        error = torch.square(
            self.dof_pos_history[:, :n]
            - 2 * self.dof_pos_history[:, n : 2 * n]
            + self.dof_pos_history[:, 2 * n :]
        )
        return -torch.mean(error, dim=1)

    def _reward_collision(self):
        """Penalize collisions on selected bodies"""
        return -torch.sum(
            1.0
            * (
                torch.norm(
                    self.contact_forces[:, self.penalised_contact_indices, :],
                    dim=-1,
                )
                > 0.1
            ),
            dim=1,
        )

    def _reward_termination(self):
        # Terminal reward / penalty
        return -self.terminated.float()

    def _reward_dof_pos_limits(self):
        """Penalize dof positions too close to the limit"""
        # * lower limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.0)
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.0)
        return -torch.mean(out_of_limits, dim=1)

    def _reward_dof_pos_target_limits(self):
        """Penalize commanded positions outside the configured soft limits."""
        limits = self.dof_pos_limits.index_select(0, self.actuated_dof_indices)
        center = 0.5 * (limits[:, 0] + limits[:, 1])
        full_range = limits[:, 1] - limits[:, 0]
        soft_half_range = 0.5 * full_range * self.cfg.reward_settings.soft_dof_pos_limit
        lower = center - soft_half_range
        upper = center + soft_half_range
        target = (
            self.default_dof_pos.index_select(1, self.actuated_dof_indices)
            + self.dof_pos_target
        )
        violation = (lower - target).clip(min=0.0)
        violation += (target - upper).clip(min=0.0)
        return -torch.mean(violation / full_range, dim=1)

    def _reward_dof_vel_limits(self):
        """Penalize dof velocities too close to the limit"""
        # * clip to max error = 1 rad/s per joint to avoid huge penalties
        limit = self.cfg.reward_settings.soft_dof_vel_limit
        error = self.dof_vel.abs() - self.dof_vel_limits * limit
        return -torch.mean(error.clip(min=0.0, max=1.0), dim=1)

    def _reward_torque_limits(self):
        """penalize torques too close to the limit"""
        limit = self.cfg.reward_settings.soft_torque_limit
        error = self.torques.abs() - self.actuated_torque_limits * limit
        return -torch.mean(error.clip(min=0.0, max=1.0), dim=1)
