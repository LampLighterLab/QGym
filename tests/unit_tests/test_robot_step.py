"""The step the robot runs reproduces the task it was trained in."""

import pytest
import torch

from gym.envs.base.robot_step import RobotStep, on_robot
from gym.envs.go2.go2 import Go2
from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg
from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg
from gym.utils import masked_update
from gym.utils.helpers import class_to_dict
from gym.utils.task_registry import select_backend, task_registry
from learning.modules import Actor


class SmoothTrot(Go2Trot):
    robot_state = Go2Trot.robot_state + ["smooth_target"]

    def _init_buffers(self):
        super()._init_buffers()
        self.smooth_target = torch.zeros_like(self.dof_pos_target)

    @on_robot
    def _pre_decimation_step(self):
        self.smooth_target = 0.7 * self.smooth_target + 0.3 * self.dof_pos_target
        self.dof_pos_target = self.smooth_target.clone()


@pytest.fixture(
    params=[
        (Go2Trot, Go2TrotCfg, Go2TrotRunnerCfg),
        (SmoothTrot, Go2TrotCfg, Go2TrotRunnerCfg),
        (Go2, Go2Cfg, Go2RunnerCfg),
    ],
    ids=["go2trot", "both hooks", "go2"],
)
def trained(request):
    task_class, cfg_class, runner_cfg_class = request.param
    cfg, runner_cfg = cfg_class(), runner_cfg_class()
    cfg.seed = 5
    cfg.env.num_envs = 4
    cfg.env.episode_length_s = 0.5
    cfg.commands.resampling_time = 0.1
    cfg.push_robots.interval_s = 0.2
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
def test_robot_step_matches_training_through_a_rollout(trained, monkeypatch):
    task, actor, actor_cfg = trained
    step = RobotStep(task, actor, actor_cfg)
    remembered = {}
    update_target_history = task._update_target_history

    def between_the_hooks():
        update_target_history()
        remembered.update(_read(task, task.robot_state))

    monkeypatch.setattr(task, "_update_target_history", between_the_hooks)
    # Training restarts a robot at random. The real one only ever continues.
    continued = torch.zeros(task.num_envs, dtype=torch.bool)
    state, joint_targets, resets = None, None, 0

    for _ in range(120):
        obs = task.get_states(actor_cfg["obs"])
        task.set_states(actor_cfg["actions"], actor.act_inference(obs))
        task.step()

        if state is None:
            state = {name: value.clone() for name, value in remembered.items()}
            joint_targets = task.dof_pos_target + task.default_dof_pos
        expected = task.dof_pos_target + task.default_dof_pos
        assert torch.equal(joint_targets[continued], expected[continued])
        for name, value in state.items():
            assert torch.equal(value[continued], remembered[name][continued]), name
            masked_update(value, remembered[name], ~continued)

        task.randomize_commands_and_pushes()
        joint_targets, obs, state = step(_read(task, task.robot_inputs), state)
        assert torch.equal(obs, task.get_states(actor_cfg["obs"]))

        done = task.timed_out | task.terminated
        task._reset_idx(done)
        continued = ~done
        resets += done.sum().item()

    assert resets > 0


def test_robot_step_starts_and_runs_alone(trained):
    task, actor, actor_cfg = trained
    step = RobotStep(task, actor, actor_cfg)
    inputs = {name: value[:1] for name, value in _read(task, task.robot_inputs).items()}

    start = step.start_state()
    joint_targets, _, state = step(inputs, start)

    assert joint_targets.shape == (1, task.num_actuators)
    assert state.keys() == start.keys() == set(task.robot_state)
    assert {n: v.shape for n, v in state.items()} == {
        n: v.shape for n, v in start.items()
    }


def test_simulation_only_signals_do_not_exist_on_the_robot(trained):
    task, actor, actor_cfg = trained
    actor_cfg = {**actor_cfg, "obs": actor_cfg["obs"] + ["base_lin_vel"]}
    step = RobotStep(task, actor, actor_cfg)

    with pytest.raises(AttributeError, match="base_lin_vel"):
        step(_read(task, task.robot_inputs), step.start_state())


def test_commands_arrive_after_the_first_hook(trained, monkeypatch):
    task, actor, actor_cfg = trained
    hook = on_robot(lambda self: self.commands.clone())
    monkeypatch.setattr(type(task), "_post_decimation_step", hook)
    step = RobotStep(task, actor, actor_cfg)

    with pytest.raises(AttributeError, match="commands"):
        step(_read(task, task.robot_inputs), step.start_state())


def test_hook_that_go2d_cannot_run_is_refused(trained, monkeypatch):
    task, actor, actor_cfg = trained
    hook = on_robot(lambda self: None)
    monkeypatch.setattr(type(task), "_pre_compute_torques", hook)

    with pytest.raises(ValueError, match="cannot run _pre_compute_torques"):
        RobotStep(task, actor, actor_cfg)
