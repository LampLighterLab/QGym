import pytest
import torch

from gym.envs.go2.go2trot import Go2Trot
from gym.envs.go2.go2trot_config import Go2TrotCfg, Go2TrotRunnerCfg
from gym.envs.pendulum.pendulum_config import PendulumCfg, PendulumRunnerCfg
from gym.envs.pendulum.pendulum_SAC_config import PendulumSACCfg, PendulumSACRunnerCfg
from gym.utils.task_registry import select_backend, task_registry


@pytest.fixture
def trot():
    cfg = Go2TrotCfg()
    cfg.seed = 3
    cfg.env.num_envs = 4
    cfg.commands.resampling_time = cfg.push_robots.interval_s = 0.04
    task_registry.convert_frequencies_to_params(cfg, Go2TrotRunnerCfg())
    backend = select_backend("mujoco")
    try:
        yield Go2Trot(cfg, "cpu", True, backend)
    finally:
        backend.close()


@torch.no_grad()
def test_commands_and_pushes_change_on_schedule_and_never_inside_a_step(trot):
    trot.common_step_counter = 0
    for due in (False, True, False, True):
        commands = trot.commands.clone()
        trot.step()
        assert torch.equal(trot.commands, commands)

        velocity = trot.root_states[:, 7:10].clone()
        trot.randomize_commands_and_pushes()
        assert torch.equal(trot.commands, commands) != due
        assert torch.equal(trot.root_states[:, 7:10], velocity) != due


@pytest.mark.parametrize(
    "runner_class, task_name, cfg_class, runner_cfg_class",
    [
        ("OnPolicyRunner", "pendulum", PendulumCfg, PendulumRunnerCfg),
        ("MyRunner", "pendulum", PendulumCfg, PendulumRunnerCfg),
        ("OffPolicyRunner", "sac_pendulum", PendulumSACCfg, PendulumSACRunnerCfg),
    ],
)
def test_training_changes_commands_after_the_rewards_and_before_the_reset(
    tmp_path, monkeypatch, runner_class, task_name, cfg_class, runner_cfg_class
):
    cfg, train_cfg = cfg_class(), runner_cfg_class()
    cfg.seed = 7
    cfg.env.num_envs = 4
    train_cfg.log_dir = str(tmp_path)
    train_cfg.runner_class_name = runner_class
    train_cfg.critic.critic_class_name = "Critic"
    train_cfg.runner.max_iterations = 1
    train_cfg.algorithm.batch_size = 8
    train_cfg.algorithm.max_gradient_steps = 1
    if runner_class == "OffPolicyRunner":
        train_cfg.algorithm.initial_fill = 2
        train_cfg.algorithm.storage_size = 32
        train_cfg.runner.num_steps_per_env = 2
    else:
        train_cfg.algorithm.rollout_size = 8
    task_registry.convert_frequencies_to_params(cfg, train_cfg)
    env = task_registry.make_env(task_name, cfg, "cpu", True, "mujoco")
    try:
        runner = task_registry.make_alg_runner(env, train_cfg)
        assert type(runner).__name__ == runner_class
        calls = []
        for owner, name in (
            (env, "step"),
            (runner, "update_rewards_dict"),
            (env, "randomize_commands_and_pushes"),
            (runner, "reset_envs"),
        ):
            original = getattr(owner, name)

            def recorded(*args, name=name, original=original):
                calls.append(name)
                return original(*args)

            monkeypatch.setattr(owner, name, recorded)
        runner.learn()

        graded = [i for i, name in enumerate(calls) if name == "update_rewards_dict"]
        assert graded
        for i in graded:
            assert calls[i - 1 : i + 3] == [
                "step",
                "update_rewards_dict",
                "randomize_commands_and_pushes",
                "reset_envs",
            ]
    finally:
        env._backend.close()
