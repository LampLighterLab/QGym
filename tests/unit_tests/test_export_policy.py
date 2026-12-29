"""An exported policy file does on the robot what the trained task did."""

import os
from pathlib import Path
import shutil

import onnx
import onnxruntime
import pytest
import torch

from gym import GYM_ROOT_DIR
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg
from gym.utils.helpers import class_to_dict, select_run
from gym.utils.policy_file import MOTORS, TOLERANCE, replay_error
from learning.modules import Actor, Critic
from scripts import export_policy

NUM_OBS = 48
NUM_CRITIC_OBS = 52
CLOCK = "2 * torch.pi * self.dt * self.phase_frequency"


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """A finished training run: saved source and one checkpoint."""
    monkeypatch.setattr(export_policy, "GYM_ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(export_policy, "_commit", lambda: "test")
    run_dir = tmp_path / "logs" / "go2trot" / "a_run"
    shutil.copytree(
        Path(GYM_ROOT_DIR, "gym", "envs"),
        run_dir / "files" / "gym" / "envs",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    torch.manual_seed(0)
    cfg = Go2TrotRunnerCfg()
    actor = Actor(NUM_OBS, len(MOTORS), **class_to_dict(cfg.actor))
    critic = Critic(NUM_CRITIC_OBS, **class_to_dict(cfg.critic))
    checkpoint = {
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "iter": 7,
    }
    torch.save(checkpoint, run_dir / "model_7.pt")
    return run_dir


def _export(*flags):
    args = export_policy.get_export_args(["--task", "go2trot", *flags])
    with torch.no_grad():
        return export_policy.export(args)


def _edit(path, old, new):
    source = path.read_text()
    assert source.count(old) == 1
    path.write_text(source.replace(old, new))


def _metadata(path):
    return {entry.key: entry.value for entry in onnx.load(path).metadata_props}


def _first_step(path, q=None):
    metadata = _metadata(path)
    session = onnxruntime.InferenceSession(path)
    inputs = {i.name: torch.zeros(i.shape).numpy() for i in session.get_inputs()}
    inputs["quaternion"][0, 0] = 1.0
    inputs["phase_frequency"][:] = float(metadata["start.phase_frequency"])
    if q is not None:
        inputs["q"][:] = q
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(None, inputs)))


def test_file_replays_its_recorded_run_and_describes_itself(run_dir):
    path = _export()

    assert path == run_dir / "policy_7.onnx"
    assert replay_error(path.read_bytes()) < 1e-5
    metadata = _metadata(path)
    assert metadata["format"] == "1"
    assert float(metadata["rate_hz"]) == Go2TrotCfg.control.ctrl_frequency
    assert metadata["checkpoint"] == "logs/go2trot/a_run/model_7.pt"
    assert metadata["controller"] == "saved with run"
    assert [float(v) for v in metadata["command_min"].split()] == [-0.5, -0.5, -1.5]
    assert [float(v) for v in metadata["command_max"].split()] == [2.0, 0.5, 1.5]
    assert float(metadata["start.phase_frequency"]) == 2.0


def test_file_uses_the_go2_motor_order_and_the_trained_gains(run_dir):
    # Motor order is front right, front left, rear right, rear left. The actor
    # reads front left, front right, rear left, rear right.
    q = torch.arange(12.0).numpy()
    step = _first_step(_export(), q)

    cfg = Go2TrotCfg()
    default = torch.tensor(4 * [0.0, 0.96, -1.36])
    scale = torch.tensor(cfg.scaling.dof_pos_obs)
    actor_order = torch.tensor([3.0, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
    torch.testing.assert_close(
        torch.from_numpy(step["observations"][0, 9:21]),
        (actor_order - default) / scale,
    )
    assert (step["kp"] == cfg.control.stiffness["hip"]).all()
    assert (step["kd"] == cfg.control.damping["hip"]).all()


def test_later_edits_do_not_change_an_older_policy(run_dir):
    _edit(run_dir / "files/gym/envs/go2/go2trot.py", CLOCK, "3 * " + CLOCK)

    as_trained = _first_step(_export())["next_phase"].item()
    as_edited = _first_step(_export("--current_code"))["next_phase"].item()

    assert as_trained == pytest.approx(3 * as_edited)


def test_original_cfg_run_keeps_its_own_task_and_the_carried_configs(run_dir):
    trained = run_dir / "files/gym/envs"
    carried = run_dir / "files/original_cfg/gym/envs"
    shutil.copytree(trained, carried)
    (carried / "base/robot_step.py").unlink()
    _edit(trained / "go2/go2trot.py", CLOCK, "3 * " + CLOCK)
    _edit(carried / "go2/go2trot_config.py", "0.5, 1.0, 2.0]", "0.5, 1.0]")

    exported = _export()
    clock = _first_step(exported)["next_phase"].item()
    unedited_clock = _first_step(_export("--current_code"))["next_phase"].item()

    assert clock == pytest.approx(3 * unedited_clock)
    assert float(_metadata(exported)["command_max"].split()[0]) == 1.0


def test_export_does_not_make_an_older_run_the_latest(run_dir):
    newer_run = run_dir.with_name("newer_run")
    newer_run.mkdir()
    shutil.copy(run_dir / "model_7.pt", newer_run)
    os.utime(run_dir / "model_7.pt", (1, 1))

    _export("--load_run", run_dir.name)

    assert select_run(str(run_dir.parent), -1) == str(newer_run)


def test_hook_that_was_not_marked_is_noticed(run_dir):
    _edit(run_dir / "files/gym/envs/go2/go2trot.py", "    @on_robot\n", "")

    with pytest.raises(ValueError, match="not marked @on_robot"):
        _export()


def test_hook_that_reads_commands_too_early_is_refused(run_dir):
    _edit(
        run_dir / "files/gym/envs/go2/go2trot.py",
        CLOCK,
        CLOCK.replace("self.phase_frequency", "self.commands[:, :1]"),
    )

    with pytest.raises(AttributeError, match="no attribute 'commands'"):
        _export()


def test_run_without_a_saved_controller_is_refused(run_dir):
    (run_dir / "files/gym/envs/base/robot_step.py").unlink()

    with pytest.raises(SystemExit, match="--current_code"):
        _export()


def test_replay_notices_a_changed_network(run_dir):
    model = onnx.load(_export())
    weights = max(model.graph.initializer, key=lambda tensor: len(tensor.raw_data))
    values = onnx.numpy_helper.to_array(weights) * 1.1
    weights.CopyFrom(onnx.numpy_helper.from_array(values, weights.name))

    assert replay_error(model.SerializeToString()) > TOLERANCE
