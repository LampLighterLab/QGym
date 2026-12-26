"""Recorded MuJoCo Warp physics must match launching the same kernels directly."""

import pytest
import torch

from gym.envs.base.domain_randomization import DomainRandomizationCfg
from tests.unit_tests.conftest import _make_mini_cheetah_cfg

pytestmark = pytest.mark.warp

NUM_ENVS = 16
DEVICE = "cuda:0"


@pytest.fixture
def make_backend(request):
    if not torch.cuda.is_available():
        pytest.fail("Warp tests requested but CUDA is not available", pytrace=False)
    from gym.envs.base.mujoco_warp_backend import MuJocoWarpBackend

    class EagerWarpBackend(MuJocoWarpBackend):
        def _record(self, *operations):
            return operations

        def _replay(self, operations):
            with self._wp_ctx:
                for operation in operations:
                    operation(self._m, self._d)

    def make(eager=False):
        backend = EagerWarpBackend() if eager else MuJocoWarpBackend()
        request.addfinalizer(backend.close)
        backend.setup(_make_mini_cheetah_cfg(), num_envs=NUM_ENVS, device=DEVICE)
        _drop_above_ground(backend)
        return backend

    return make


def _drop_above_ground(backend):
    worlds = torch.linspace(-1.0, 1.0, NUM_ENVS, device=DEVICE)
    backend.dof_pos[:] = torch.tensor([0.0, -0.8, 1.6], device=DEVICE).repeat(4)
    backend.dof_vel[:] = worlds[:, None]
    backend.root_states.zero_()
    backend.root_states[:, 2] = 0.32
    backend.root_states[:, 3] = torch.sin(0.2 * worlds)
    backend.root_states[:, 6] = torch.cos(0.2 * worlds)
    backend.root_states[:, 7] = worlds
    backend.reset_state(torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE))


def _native_state(backend):
    import warp as wp

    solver_start = wp.to_torch(backend._d.qacc_warmstart)
    return [backend._qpos_t, backend._qvel_t, solver_start]


def test_steps_and_resets_launch_no_kernels_from_python(make_backend, monkeypatch):
    import warp as wp

    backend = make_backend()

    def fail(*args, **kwargs):
        raise AssertionError("physics launched a kernel instead of replaying a graph")

    monkeypatch.setattr(wp, "launch", fail)
    monkeypatch.setattr(wp, "launch_tiled", fail)

    backend.step(torch.zeros_like(backend.dof_vel))
    backend.reset_state(torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE))
    backend.set_all_root_states()


def test_replayed_steps_and_resets_match_eager_through_contact(make_backend):
    eager, replayed = make_backend(eager=True), make_backend()
    pose = eager.dof_pos.clone()
    worlds_in_contact = torch.zeros(NUM_ENVS, dtype=torch.bool, device=DEVICE)

    for step in range(150):
        for source, target in zip(_native_state(eager), _native_state(replayed)):
            target.copy_(source)
        disturbance = torch.sin(torch.arange(eager.num_dof, device=DEVICE) + 0.3 * step)
        torques = 20.0 * (pose - eager.dof_pos) - 0.5 * eager.dof_vel + disturbance
        eager.step(torques)
        replayed.step(torques)
        if step % 50 == 49:
            mask = torch.arange(NUM_ENVS, device=DEVICE) % 3 == 0
            for backend in (eager, replayed):
                backend.dof_pos[mask] = pose[mask]
                backend.root_states[mask, 2] = 0.4
                backend.reset_state(mask)

        worlds_in_contact |= eager.contact_forces.norm(dim=-1).amax(dim=1) > 1.0
        # About ten times the difference between two eager backends.
        for name, tolerance in (
            ("dof_pos", 1e-6),
            ("dof_vel", 3e-4),
            ("root_states", 1e-4),
            ("rigid_body_states", 1e-4),
            ("contact_forces", 2e-2),
        ):
            torch.testing.assert_close(
                getattr(replayed, name),
                getattr(eager, name),
                rtol=0,
                atol=tolerance,
                msg=lambda text, name=name: f"{name}, step {step}: {text}",
            )
    assert worlds_in_contact.all()


def _queue_slow_work():
    product = torch.full((2048, 2048), 1.0 / 2048, device=DEVICE)
    for _ in range(100):
        product = product @ product


def _step_with_late_torques(backend):
    torques = torch.zeros_like(backend.dof_vel)
    _queue_slow_work()
    torques.fill_(5.0)
    backend.step(torques)
    return backend.dof_vel


def _reset(backend):
    backend.root_states[:, 2] = 3.0
    backend.reset_state(torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE))
    return backend.rigid_body_states


def _set_root_states(backend):
    backend.root_states[:, 2] = 3.0
    backend.set_all_root_states()
    return backend.rigid_body_states


def _double_link_masses(backend):
    import warp as wp

    scales = torch.full((NUM_ENVS, backend.num_bodies), 2.0, device=DEVICE)
    backend.set_link_mass_scale(torch.arange(NUM_ENVS, device=DEVICE), scales)
    return wp.to_torch(backend._m.body_subtreemass)


@pytest.mark.parametrize("separate_stream", [False, True])
@pytest.mark.parametrize(
    "operation",
    [_step_with_late_torques, _reset, _set_root_states, _double_link_masses],
)
def test_physics_keeps_its_place_in_the_callers_stream(
    make_backend, monkeypatch, operation, separate_stream
):
    import warp as wp

    monkeypatch.setattr(
        DomainRandomizationCfg.startup, "link_mass_scale_range", [0.5, 2.0]
    )
    expected = operation(make_backend()).clone()
    backend = make_backend()
    stream = torch.cuda.Stream() if separate_stream else torch.cuda.default_stream()
    warp_stream = wp.stream_to_torch(DEVICE)
    torch.cuda.synchronize()

    with torch.cuda.stream(warp_stream):
        _queue_slow_work()
    assert not warp_stream.query()
    with torch.cuda.stream(stream):
        actual = operation(backend).clone()
    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=0, atol=3e-4)
