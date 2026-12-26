"""Real runners count each collected observation once, then save and restore it."""

import pytest
import torch

from gym.envs.pendulum.pendulum_config import PendulumCfg, PendulumRunnerCfg
from gym.envs.pendulum.pendulum_SAC_config import PendulumSACCfg, PendulumSACRunnerCfg
from gym.utils.task_registry import task_registry
from learning.runners.off_policy_runner import storage as replay

ENVS = 4
ITERATIONS = 2


@pytest.fixture
def make_runner(tmp_path):
    environments = []
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)

    def make(task, cfg, train_cfg, **algorithm):
        cfg.seed = 7
        cfg.env.num_envs = ENVS
        train_cfg.actor.normalize_obs = train_cfg.critic.normalize_obs = True
        train_cfg.runner.max_iterations = ITERATIONS
        train_cfg.log_dir = str(tmp_path)
        for name, value in algorithm.items():
            setattr(train_cfg.algorithm, name, value)
        task_registry.convert_frequencies_to_params(cfg, train_cfg)
        env = task_registry.make_env(task, cfg, "cpu", True, "mujoco")
        environments.append(env)
        return task_registry.make_alg_runner(env, train_cfg)

    yield make
    for env in environments:
        env._backend.close()
    torch.set_num_threads(old_threads)


def _assert_restored(runner, networks, path):
    expected = {
        name: {k: v.clone() for k, v in network.obs_rms.state_dict().items()}
        for name, network in networks.items()
    }
    for network in networks.values():
        for value in network.obs_rms.state_dict().values():
            value.zero_()
    runner.load(path)
    runner.switch_to_eval()
    with torch.no_grad():
        assert torch.isfinite(runner.get_inference_actions()).all()
    for name, network in networks.items():
        torch.testing.assert_close(
            dict(network.obs_rms.state_dict()), expected[name], rtol=0, atol=0
        )


def test_ppo_counts_burn_in_and_each_rollout_once(make_runner, tmp_path):
    rollout_size = 32
    runner = make_runner(
        "pendulum",
        PendulumCfg(),
        PendulumRunnerCfg(),
        rollout_size=rollout_size,
        batch_size=16,
        max_gradient_steps=6,
    )
    runner.learn()

    burn_in = 100 * ENVS
    networks = {"actor": runner.alg.actor, "critic": runner.alg.critic}
    for network in networks.values():
        assert network.obs_rms.count == 1 + burn_in + ITERATIONS * rollout_size
    _assert_restored(runner, networks, tmp_path / f"model_{ITERATIONS}.pt")


def test_sac_statistics_match_every_transition_and_target_critic(make_runner, tmp_path):
    train_cfg = PendulumSACRunnerCfg()
    train_cfg.runner.num_steps_per_env = 2
    runner = make_runner(
        "sac_pendulum",
        PendulumSACCfg(),
        train_cfg,
        initial_fill=3,
        storage_size=32,
        batch_size=8,
        max_gradient_steps=2,
    )
    runner.learn()

    data = replay.get_data()
    assert data.shape == (3 + ITERATIONS * 2, ENVS)  # Nothing was overwritten.
    critic_input = torch.cat((data["critic_obs"], data["actions"]), dim=-1)
    critics = ("critic_1", "critic_2", "target_critic_1", "target_critic_2")
    inputs = {"actor": data["actor_obs"]} | dict.fromkeys(critics, critic_input)
    networks = {name: getattr(runner.alg, name) for name in inputs}
    for name, network in networks.items():
        samples = inputs[name].reshape(-1, inputs[name].shape[-1]).double()
        count = len(samples) + 1
        assert network.obs_rms.count == count
        torch.testing.assert_close(
            network.obs_rms.running_mean, samples.sum(0) / count, atol=1e-6, rtol=1e-6
        )
    _assert_restored(runner, networks, tmp_path / f"model_{ITERATIONS}.pt")
