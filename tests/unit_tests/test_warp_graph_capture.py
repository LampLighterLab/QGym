"""Recorded MuJoCo Warp physics must be used when requested, and change nothing.

A silent fallback to eager launches would only show up as slow training, so the
first test counts launches. GPU contact solving is not bitwise repeatable, so
the comparison restarts both backends from one state before every step instead
of letting rounding differences grow along two trajectories.
"""

import pytest
import torch

from gym.envs.base.mujoco_config import MuJoCoCfg
from scripts.train import get_train_args, setup
from tests.unit_tests.conftest import _make_mini_cheetah_cfg

NUM_ENVS = 16
DEVICE = "cuda:0"


def test_graph_capture_is_off_unless_requested():
    assert MuJoCoCfg.graph_capture is False
    assert get_train_args(["--task", "go2trot"]).graph_capture is False


@pytest.mark.parametrize(
    "target", [["--device", "cpu"], ["--backend", "vsim", "--device", "cuda:0"]]
)
def test_train_rejects_graph_capture_without_mujoco_warp(target):
    args = get_train_args(["--task", "go2trot", "--graph_capture", *target])
    with pytest.raises(ValueError, match="requires --backend mujoco on a CUDA"):
        setup(args)


@pytest.fixture
def make_backend():
    if not torch.cuda.is_available():
        pytest.fail("Warp tests requested but CUDA is not available", pytrace=False)
    from gym.envs.base.mujoco_warp_backend import MuJocoWarpBackend

    backends = []

    def make(graph_capture):
        cfg = _make_mini_cheetah_cfg()
        cfg.mujoco.graph_capture = graph_capture
        backend = MuJocoWarpBackend()
        backend.setup(cfg, num_envs=NUM_ENVS, device=DEVICE, task=None)
        backends.append(backend)
        _drop_above_ground(backend)
        return backend

    yield make
    for backend in backends:
        backend.close()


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


@pytest.mark.warp
@pytest.mark.parametrize("graph_capture", [False, True], ids=["eager", "replayed"])
def test_requested_physics_is_replayed_without_python_launches(
    make_backend, monkeypatch, graph_capture
):
    import warp as wp

    backend = make_backend(graph_capture)
    calls = {"launch": 0, "launch_tiled": 0, "capture_launch": 0}

    def count(name):
        original = getattr(wp, name)

        def counted(*args, **kwargs):
            calls[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(wp, name, counted)

    for name in calls:
        count(name)

    def physics_calls(run):
        calls.update(dict.fromkeys(calls, 0))
        run()
        return calls["launch"] + calls["launch_tiled"], calls["capture_launch"]

    mask = torch.ones(NUM_ENVS, dtype=torch.bool, device=DEVICE)
    for run in (
        lambda: backend.step(torch.zeros(NUM_ENVS, 12, device=DEVICE)),
        lambda: backend.reset_state(mask),
        backend.set_all_root_states,
    ):
        launches, replays = physics_calls(run)
        if graph_capture:
            assert (launches, replays) == (0, 1)
        else:
            assert launches > 0 and replays == 0


@pytest.mark.warp
def test_recording_leaves_the_state_unchanged(make_backend):
    eager, replayed = make_backend(False), make_backend(True)
    for expected, actual in zip(_native_state(eager)[:2], _native_state(replayed)[:2]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.warp
def test_replayed_steps_and_resets_match_eager_through_contact(make_backend):
    eager, replayed = make_backend(False), make_backend(True)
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


@pytest.mark.warp
def test_replay_waits_for_torques_still_being_computed(make_backend):
    """Torch work queued before a step must finish before the replay reads it."""
    backend = make_backend(True)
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
