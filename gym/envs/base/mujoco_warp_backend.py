"""MuJoCo Warp backend. Requires a CUDA 12.4+ driver.

setup() records the physics as CUDA graphs that every step and reset replays. A
graph fixes array addresses and mjw.Option values, so later writes must be in
place. The same holds for public tensors, which tasks cache during init.

Physics runs on PyTorch's current stream, in order with the surrounding tensor
operations. MuJoCo references cvel to the tree CoM, not to each link's own CoM.
"""

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from gym.envs.base.domain_randomization import (
    contact_friction_range,
    link_mass_scale_range,
)
from gym.envs.base.mujoco_backend_base import (
    MuJocoBackendBase,
    WXYZ_TO_XYZW,
    XYZW_TO_WXYZ,
)
from gym.utils.torch_quat import quat_apply, quat_rotate_inverse


class MuJocoWarpBackend(MuJocoBackendBase):
    def __init__(self) -> None:
        super().__init__()
        self._m: mjw.Model = None
        self._d: mjw.Data = None
        self._step_graph: wp.Graph = None
        self._forward_graph: wp.Graph = None

        self._qpos_t: torch.Tensor = None
        self._qvel_t: torch.Tensor = None
        self._qfrc_t: torch.Tensor = None
        self._cfrc_t: torch.Tensor = None
        self._body_com_positions_world: torch.Tensor = None
        self._xquat_t: torch.Tensor = None
        self._cvel_t: torch.Tensor = None
        self._subtree_com_t: torch.Tensor = None
        self._body_rootid_t: torch.Tensor = None
        self._root_states_t: torch.Tensor = None
        self._rigid_body_states_t: torch.Tensor = None
        self._dof_state_t: torch.Tensor = None
        self._dof_pos_view: torch.Tensor = None
        self._dof_vel_view: torch.Tensor = None
        self._contact_forces_t: torch.Tensor = None
        self._geom_friction_t: torch.Tensor = None
        self._pair_friction_t: torch.Tensor = None
        self._randomize_contact_friction = False
        self._randomize_link_mass = False
        self._body_mass_native_t: torch.Tensor = None
        self._body_inertia_native_t: torch.Tensor = None

    @property
    def dof_pos(self) -> torch.Tensor:
        return self._dof_pos_view

    @property
    def dof_vel(self) -> torch.Tensor:
        return self._dof_vel_view

    @property
    def dof_state(self) -> torch.Tensor:
        return self._dof_state_t.view(self._num_envs * self._num_dof, 2)

    @property
    def root_states(self) -> torch.Tensor:
        return self._root_states_t

    @property
    def rigid_body_states(self) -> torch.Tensor:
        return self._rigid_body_states_t.view(self._num_envs * self._num_bodies, 13)

    def _sync_assembled_states(self) -> None:
        qpos_native = self._qpos_t[:, self._qpos_offset :]
        qvel_native = self._qvel_t[:, self._qvel_offset :]
        self._dof_pos_view.copy_(
            qpos_native.index_select(1, self._canonical_to_native_dof)
        )
        self._dof_vel_view.copy_(
            qvel_native.index_select(1, self._canonical_to_native_dof)
        )
        rbs = self._rigid_body_states_t
        body_com_positions_world = self._body_com_positions_world.index_select(
            1, self._canonical_to_native_body
        )
        xquat = self._xquat_t.index_select(1, self._canonical_to_native_body)
        cvel = self._cvel_t.index_select(1, self._canonical_to_native_body)
        tree_com_world = self._subtree_com_t.index_select(1, self._body_rootid_t)
        angular_velocity = cvel[:, :, 0:3]
        linear_velocity = cvel[:, :, 3:6] - torch.cross(
            body_com_positions_world - tree_com_world, angular_velocity, dim=-1
        )
        rbs[:, :, 0:3] = body_com_positions_world
        rbs[:, :, 3:7] = xquat[:, :, WXYZ_TO_XYZW]
        rbs[:, :, 7:10] = linear_velocity
        rbs[:, :, 10:13] = angular_velocity
        if self._has_free_joint:
            self._root_states_t.copy_(rbs[:, self._root_body_index])
        cfrc = self._cfrc_t.index_select(1, self._canonical_to_native_body)
        self._contact_forces_t.copy_(cfrc[..., 3:6])

    @property
    def contact_forces(self) -> torch.Tensor:
        return self._contact_forces_t

    @property
    def contact_friction(self) -> torch.Tensor:
        return self._contact_friction_t

    def set_contact_friction(
        self,
        env_ids: torch.Tensor,
        coefficients: torch.Tensor,
    ) -> None:
        ids, values = self._prepare_contact_friction_update(env_ids, coefficients)
        if ids.numel() == 0:
            return
        if not self._randomize_contact_friction:
            raise RuntimeError(
                "contact-friction randomization was not enabled before setup"
            )
        self._contact_friction_t[ids] = values
        self._geom_friction_t[ids, :, 0] = values[:, None]
        if self._pair_friction_t is not None:
            self._pair_friction_t[ids, :, 0:2] = values[:, None, None]

    def set_link_mass_scale(
        self,
        env_ids: torch.Tensor,
        scales: torch.Tensor,
    ) -> None:
        ids, values = self._prepare_link_mass_scale_update(env_ids, scales)
        if ids.numel() == 0:
            return
        if not self._randomize_link_mass:
            raise RuntimeError("link-mass randomization was not enabled before setup")

        masses = self._nominal_link_mass * values
        inertias = self._nominal_link_inertia * values.unsqueeze(-1)
        self._link_mass_t[ids] = masses
        self._link_inertia_t[ids] = inertias
        body_ids = self._canonical_to_native_body
        self._body_mass_native_t[ids[:, None], body_ids[None, :]] = masses
        self._body_inertia_native_t[ids[:, None], body_ids[None, :]] = inertias

        with wp.ScopedStream(wp.stream_from_torch(self._device)):
            mjw.set_const(self._m, self._d)
        self._sync_assembled_states()

    def setup(self, cfg, num_envs: int, device: str, task=None) -> None:
        self._device = device
        self._num_envs = num_envs
        self._randomize_contact_friction = contact_friction_range(cfg) is not None
        self._randomize_link_mass = link_mass_scale_range(cfg) is not None

        wp.init()
        self._wp_ctx = wp.ScopedDevice(device)

        mjm = self._load_model(cfg)
        self._configure_model(mjm, cfg, device)
        self._run_task_callbacks(mjm, task)
        self._initialize_link_properties(mjm, num_envs, device)

        with self._wp_ctx:
            self._m = mjw.put_model(mjm, batch_sizes=self._randomized_fields(mjm))
            mjd = mujoco.MjData(mjm)
            # Not mj_forward: the zero pose may intersect the ground and exceed njmax.
            mujoco.mj_kinematics(mjm, mjd)
            mujoco.mj_comPos(mjm, mjd)
            mujoco.mj_comVel(mjm, mjd)
            njmax = mjm.njmax if mjm.njmax > 0 else None
            self._d = mjw.put_data(mjm, mjd, nworld=num_envs, njmax=njmax)
            self._bind_native_tensors(mjm)

        self._allocate_public_tensors()
        self._sync_assembled_states()
        self._record_physics()

    def _randomized_fields(self, mjm) -> dict[str, int] | None:
        fields = []
        if self._randomize_contact_friction:
            fields.append("geom_friction")
            if mjm.npair:
                fields.append("pair_friction")
        if self._randomize_link_mass:
            fields += [
                "body_mass",
                "body_inertia",
                "body_subtreemass",
                "body_invweight0",
                "dof_invweight0",
            ]
        return dict.fromkeys(fields, self._num_envs) or None

    def _bind_native_tensors(self, mjm) -> None:
        self._qpos_t = wp.to_torch(self._d.qpos)
        self._qvel_t = wp.to_torch(self._d.qvel)
        self._qfrc_t = wp.to_torch(self._d.qfrc_applied)
        self._cfrc_t = wp.to_torch(self._d.cfrc_ext)
        self._body_com_positions_world = wp.to_torch(self._d.xipos)
        self._xquat_t = wp.to_torch(self._d.xquat)
        self._cvel_t = wp.to_torch(self._d.cvel)
        self._subtree_com_t = wp.to_torch(self._d.subtree_com)
        self._body_rootid_t = (
            wp.to_torch(self._m.body_rootid)
            .index_select(0, self._canonical_to_native_body)
            .long()
        )
        if self._randomize_contact_friction:
            self._geom_friction_t = wp.to_torch(self._m.geom_friction)
            if mjm.npair:
                self._pair_friction_t = wp.to_torch(self._m.pair_friction)
        if self._randomize_link_mass:
            self._body_mass_native_t = wp.to_torch(self._m.body_mass)
            self._body_inertia_native_t = wp.to_torch(self._m.body_inertia)

    def _allocate_public_tensors(self) -> None:
        num_envs, num_bodies, device = self._num_envs, self._num_bodies, self._device
        self._root_states_t = torch.zeros(num_envs, 13, device=device)
        self._root_states_t[:, 6] = 1.0
        self._rigid_body_states_t = torch.zeros(num_envs, num_bodies, 13, device=device)
        self._rigid_body_states_t[:, :, 6] = 1.0
        self._dof_state_t = torch.zeros(num_envs, self._num_dof, 2, device=device)
        self._dof_pos_view = self._dof_state_t[..., 0]
        self._dof_vel_view = self._dof_state_t[..., 1]
        self._contact_forces_t = torch.zeros(num_envs, num_bodies, 3, device=device)
        self._contact_friction_t = torch.full(
            (num_envs,), self._nominal_contact_friction, device=device
        )

    def _record_physics(self) -> None:
        update_contact_forces = mjw.rne_postconstraint
        update_integrated_poses = (mjw.kinematics, mjw.com_pos, mjw.com_vel)
        self._step_graph = self._record(
            mjw.forward, mjw.euler, update_contact_forces, *update_integrated_poses
        )
        self._forward_graph = self._record(mjw.forward)

    def _record(self, *operations) -> wp.Graph:
        with self._wp_ctx, wp.ScopedCapture() as capture:
            for operation in operations:
                operation(self._m, self._d)
        return capture.graph

    def _replay(self, graph: wp.Graph) -> None:
        wp.capture_launch(graph, stream=wp.stream_from_torch(self._device))

    def step(self, torques: torch.Tensor) -> None:
        native_torques = torques.index_select(1, self._native_to_canonical_dof)
        self._qfrc_t[:, self._qvel_offset :].copy_(native_torques)
        self._replay(self._step_graph)
        self._sync_assembled_states()

    def reset_state(self, reset_mask: torch.Tensor) -> None:
        mask = reset_mask.unsqueeze(1)
        clamped_pos = self._clamp_dof_positions(self._dof_pos_view)
        torch.where(
            mask,
            clamped_pos,
            self._dof_pos_view,
            out=self._dof_pos_view,
        )
        native_pos = self._dof_pos_view.index_select(
            1,
            self._native_to_canonical_dof,
        )
        native_vel = self._dof_vel_view.index_select(
            1,
            self._native_to_canonical_dof,
        )
        torch.where(
            mask,
            native_pos,
            self._qpos_t[:, self._qpos_offset :],
            out=self._qpos_t[:, self._qpos_offset :],
        )
        torch.where(
            mask,
            native_vel,
            self._qvel_t[:, self._qvel_offset :],
            out=self._qvel_t[:, self._qvel_offset :],
        )
        if self._has_free_joint:
            rs = self._root_states_t
            offset = quat_apply(
                rs[:, 3:7], self._root_com_offset.expand(self._num_envs, -1)
            )
            torch.where(
                mask, rs[:, :3] - offset, self._qpos_t[:, :3], out=self._qpos_t[:, :3]
            )
            torch.where(
                mask,
                rs[:, 3:7][:, XYZW_TO_WXYZ],
                self._qpos_t[:, 3:7],
                out=self._qpos_t[:, 3:7],
            )
            torch.where(
                mask,
                rs[:, 7:10] - torch.cross(rs[:, 10:13], offset, dim=-1),
                self._qvel_t[:, :3],
                out=self._qvel_t[:, :3],
            )
            torch.where(
                mask,
                quat_rotate_inverse(rs[:, 3:7], rs[:, 10:13]),
                self._qvel_t[:, 3:6],
                out=self._qvel_t[:, 3:6],
            )

        self._replay(self._forward_graph)
        self._sync_assembled_states()

    def set_all_root_states(self) -> None:
        if not self._has_free_joint:
            return
        rs = self._root_states_t
        offset = quat_apply(
            rs[:, 3:7], self._root_com_offset.expand(self._num_envs, -1)
        )
        self._qpos_t[:, :3].copy_(rs[:, :3] - offset)
        self._qpos_t[:, 3:7].copy_(rs[:, 3:7][:, XYZW_TO_WXYZ])
        self._qvel_t[:, :3].copy_(
            rs[:, 7:10] - torch.cross(rs[:, 10:13], offset, dim=-1)
        )
        self._qvel_t[:, 3:6].copy_(quat_rotate_inverse(rs[:, 3:7], rs[:, 10:13]))
        self._replay(self._forward_graph)
        self._sync_assembled_states()
