"""Actor observation noise obeys its flag independently of action exploration."""

from types import SimpleNamespace

import torch

from gym.envs.base.fixed_robot_config import FixedRobotCfgPPO
from gym.envs.base.legged_robot_config import LeggedRobotRunnerCfg
from gym.envs.base.task_skeleton import TaskSkeleton
from gym.utils.helpers import class_to_dict
from learning.runners.BaseRunner import BaseRunner
from learning.runners.on_policy_runner import OnPolicyRunner


def _runner(add_noise, runner_type=BaseRunner):
    env = TaskSkeleton(num_envs=3, device="cpu")
    env.position = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    env.velocity = torch.ones(3, 1)
    env.quiet = torch.full((3, 1), 7.0)
    env.target = torch.zeros(3, 1)
    env.scales = {"position": torch.tensor([2.0, 4.0]), "velocity": 0.5}
    runner = runner_type.__new__(runner_type)
    runner.device = "cpu"
    runner.env = env
    runner.actor_cfg = {
        "obs": ["position", "velocity", "quiet"],
        "actions": ["target"],
        "add_noise": add_noise,
        "noise": {"position": [0.2, 0.8], "velocity": 0.3},
    }
    return runner


def test_disabled_noise_returns_clean_observations_without_consuming_rng():
    runner = _runner(False)
    config = runner.actor_cfg
    with torch.random.fork_rng():
        torch.manual_seed(37)
        before = torch.get_rng_state().clone()
        noise = runner.get_noise(config["obs"], config["noise"])
        noisy = runner.get_noisy_obs(config["obs"], config["noise"])
        assert torch.equal(torch.get_rng_state(), before)
    torch.testing.assert_close(noise, torch.zeros(3, 4), rtol=0, atol=0)
    torch.testing.assert_close(noisy, runner.get_obs(config["obs"]), rtol=0, atol=0)


def test_enabled_noise_preserves_per_coordinate_physical_scaling():
    runner = _runner(True)
    config = runner.actor_cfg
    with torch.random.fork_rng():
        torch.manual_seed(37)
        expected = torch.randn(3, 4) * torch.tensor([0.1, 0.2, 0.6, 0.0])
        torch.manual_seed(37)
        noise = runner.get_noise(config["obs"], config["noise"])
    torch.testing.assert_close(noise, expected, rtol=0, atol=0)


def test_normalization_burn_in_respects_disabled_observation_noise(monkeypatch):
    runner = _runner(False, OnPolicyRunner)
    actor_inputs, normalized, resets = [], [], []
    initial = runner.get_obs(runner.actor_cfg["obs"]).clone()
    runner.critic_cfg = {"obs": ["position"]}

    def act(observations):
        actor_inputs.append(observations.clone())
        return torch.zeros(3, 1)

    def reject_sampling(*args, **kwargs):
        raise AssertionError(
            "Disabled observation noise must not draw Gaussian samples"
        )

    runner.alg = SimpleNamespace(act=act, update_normalization=normalized.append)
    runner.env.step = lambda: runner.env.position.add_(2.0)
    runner.env.randomize_commands_and_pushes = lambda: None
    runner.env.reset = lambda: resets.append(True)
    monkeypatch.setattr(torch, "randn", reject_sampling)
    runner.burn_in_normalization(n_iterations=2)
    torch.testing.assert_close(actor_inputs[0], initial, rtol=0, atol=0)
    torch.testing.assert_close(
        actor_inputs[1], initial + torch.tensor([1.0, 0.5, 0.0, 0.0]), rtol=0, atol=0
    )
    for step, observations in enumerate(normalized, start=1):
        torch.testing.assert_close(
            observations["actor_obs"],
            initial + step * torch.tensor([1.0, 0.5, 0.0, 0.0]),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            observations["critic_obs"],
            initial[:, :2] + step * torch.tensor([1.0, 0.5]),
            rtol=0,
            atol=0,
        )
    assert len(normalized) == 2
    assert resets == [True]


def test_both_runner_config_families_supply_the_required_noise_default():
    for config in (LeggedRobotRunnerCfg(), FixedRobotCfgPPO()):
        assert class_to_dict(config)["actor"]["add_noise"] is True
