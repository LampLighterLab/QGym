"""The step the robot runs reproduces the task it was trained in."""

import pytest
import torch

from gym.envs.base.legged_controller import RobotStep
from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg
from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg
from gym.utils import masked_update
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import select_backend, task_registry
from learning.modules import Actor


@pytest.fixture(
    params=[(Go2Trot, Go2TrotCfg, Go2TrotRunnerCfg), (Go2, Go2Cfg, Go2RunnerCfg)],
    ids=["go2trot", "go2"],
)
def trained(request):
    task_class, cfg_class, runner_cfg_class = request.param
    cfg, runner_cfg = cfg_class(), runner_cfg_class()
    cfg.seed = 5
    cfg.env.num_envs = 4
    cfg.env.episode_length_s = 0.5
    task_registry.convert_frequencies_to_params(cfg, runner_cfg)
    torch.manual_seed(5)
    backend = select_backend("mujoco")
    try:
        task = task_class(cfg, "cpu", True, backend)
        actor_cfg = class_to_dict(runner_cfg.actor)
        num_obs = task.get_states(actor_cfg["obs"]).shape[1]
        actor = Actor(num_obs, task.num_actuators, **actor_cfg).eval()
        yield task, actor, actor_cfg
    finally:
        backend.close()


def _read(task, names):
    return {name: getattr(task, name).clone() for name in names}


@torch.no_grad()
def test_robot_step_matches_training_through_a_rollout(trained):
    task, actor, actor_cfg = trained
    step = RobotStep(task, actor, actor_cfg)
    state = _read(task, step.start_state())
    resets = 0

    for _ in range(120):
        joint_targets, obs, state = step(
            _read(task, step.controller.robot_inputs), state
        )

        expected_obs = task.get_states(actor_cfg["obs"])
        assert torch.equal(obs, expected_obs)
        task.set_states(actor_cfg["actions"], actor.act_inference(expected_obs))
        assert torch.equal(joint_targets, task.dof_pos_target + task.default_dof_pos)

        task.step()
        reset_mask = task.timed_out | task.terminated
        task._reset_idx(reset_mask)
        resets += reset_mask.sum().item()
        # Training restarts the state at random. The robot only ever continues.
        for name, value in state.items():
            masked_update(value, getattr(task, name), reset_mask)
            assert torch.equal(value, getattr(task, name)), name

    assert resets > 0


def test_robot_step_starts_and_runs_alone(trained):
    task, actor, actor_cfg = trained
    step = RobotStep(task, actor, actor_cfg)
    inputs = {
        name: value[:1]
        for name, value in _read(task, step.controller.robot_inputs).items()
    }

    start = step.start_state()
    joint_targets, _, state = step(inputs, start)

    assert joint_targets.shape == (1, task.num_actuators)
    assert state.keys() == start.keys()
    assert {n: v.shape for n, v in state.items()} == {
        n: v.shape for n, v in start.items()
    }


def test_simulation_only_signals_do_not_exist_on_the_robot(trained):
    task, actor, actor_cfg = trained
    actor_cfg = {**actor_cfg, "obs": actor_cfg["obs"] + ["base_lin_vel"]}
    step = RobotStep(task, actor, actor_cfg)

    with pytest.raises(AttributeError, match="base_lin_vel"):
        step(_read(task, step.controller.robot_inputs), step.start_state())
