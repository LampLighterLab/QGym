"""Recorded MuJoCo Warp physics must match launching the same kernels directly.

GPU contact solving is not bitwise repeatable, so the comparison restarts both
backends from one state before every step instead of letting rounding differences
grow along two trajectories.
"""

import pytest
import torch

from tests.unit_tests.conftest import _make_mini_cheetah_cfg

pytestmark = pytest.mark.warp

NUM_ENVS = 16
DEVICE = "cuda:0"


@pytest.fixture
def make_backend():
    if not torch.cuda.is_available():
        pytest.fail("Warp tests requested but CUDA is not available", pytrace=False)
    from gym.envs.base.mujoco_warp_backend import MuJocoWarpBackend

    class EagerWarpBackend(MuJocoWarpBackend):
        """Reference: launch every kernel from Python on each call."""

        def _capture(self, *operations):
            return operations

        def _replay(self, operations):
            with self._wp_ctx:
                for operation in operations:
                    operation(self._m, self._d)

    def make(eager=False):
        backend = EagerWarpBackend() if eager else MuJocoWarpBackend()
        backend.setup(_make_mini_cheetah_cfg(), num_envs=NUM_ENVS, device=DEVICE)
        _drop_above_ground(backend)
        return backend

    return make


def _drop_above_ground(backend):
    """Give every world a different tilted pose that soon reaches the ground."""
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

    # The solver starts from the previous acceleration, so it is state too.
    return [backend._qpos_t, backend._qvel_t, wp.to_torch(backend._d.qacc_warmstart)]


def test_steps_and_resets_launch_no_kernels_from_python(make_backend, monkeypatch):
    import warp as wp

    backend = make_backend()

    def fail(*args, **kwargs):
        raise AssertionError("physics launched a kernel instead of replaying a graph")

    monkeypatch.setattr(wp, "launch", fail)
    monkeypatch.setattr(wp, "launch_tiled", fail)

    backend.step(torch.zeros(NUM_ENVS, 12, device=DEVICE))
    backend.reset_state(torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE))
    backend.set_all_root_states()


def test_replayed_steps_and_resets_match_eager_through_contact(make_backend):
    eager, replayed = make_backend(eager=True), make_backend()
    pose = eager.dof_pos.clone()
    worlds_in_contact = torch.zeros(NUM_ENVS, dtype=torch.bool, device=DEVICE)

    for step in range(150):
        for source, target in zip(_native_state(eager), _native_state(replayed)):
            target.copy_(source)
        # Common torques: PD control plus a disturbance that changes every step.
        torques = 20.0 * (pose - eager.dof_pos) - 0.5 * eager.dof_vel
        torques += torch.sin(torch.arange(12, device=DEVICE) + 0.3 * step)
        eager.step(torques)
        replayed.step(torques)
        if step % 50 == 49:
            mask = torch.arange(NUM_ENVS, device=DEVICE) % 3 == 0
            for backend in (eager, replayed):
                backend.dof_pos[mask] = pose[mask]
                backend.root_states[mask, 2] = 0.4
                backend.reset_state(mask)

        worlds_in_contact |= eager.contact_forces.norm(dim=-1).amax(dim=1) > 1.0
        # Several times the difference between two eager backends in this rollout.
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


def test_replay_waits_for_torques_still_being_computed(make_backend):
    """Torch work queued before a step must finish before the replay reads it."""
    backend = make_backend()
    start = [value.clone() for value in _native_state(backend)]
    torques = torch.full((NUM_ENVS, 12), 5.0, device=DEVICE)
    averaging = torch.full((6000, 6000), 1.0 / 6000, device=DEVICE)

    def compute_slowly():
        product = averaging
        for _ in range(20):
            product = product @ averaging
        return torques * (product.mean() * 6000)

    def step_from_start(make_torques):
        for value, initial in zip(_native_state(backend), start):
            value.copy_(initial)
        backend._qfrc_t.zero_()
        torch.cuda.synchronize()
        late_torques = make_torques()
        queued = torch.cuda.Event()
        queued.record()
        still_running = not queued.query()
        backend.step(late_torques)
        return backend.dof_vel.clone(), still_running

    expected, _ = step_from_start(lambda: torques)
    compute_slowly()  # The first call loads kernels, which blocks the host.
    actual, still_running = step_from_start(compute_slowly)

    assert still_running
    torch.testing.assert_close(actual, expected, rtol=0, atol=3e-4)
