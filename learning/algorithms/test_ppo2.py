"""Observation statistics stay fixed while PPO2 collects and optimizes."""

import pytest
import torch
from tensordict import TensorDict

from learning.algorithms import PPO2
from learning.modules import Actor, Critic, SmoothActor

STEPS, ENVS, OBS = 4, 8, 3


@pytest.mark.parametrize("actor_type", [Actor, SmoothActor])
def test_statistics_update_once_per_iteration_after_optimization(actor_type):
    torch.manual_seed(5)
    alg = PPO2(
        actor_type(OBS, 2, [8], normalize_obs=True),
        Critic(OBS, [8], normalize_obs=True),
        batch_size=STEPS * ENVS // 2,
        max_gradient_steps=6,
    )
    alg.switch_to_train()
    networks = {"actor_obs": alg.actor, "critic_obs": alg.critic}
    used = {name: [] for name in networks}
    for name, network in networks.items():
        network.obs_rms.register_forward_hook(
            lambda rms, _, __, name=name: used[name].append(rms.running_mean.clone())
        )

    collected = {name: [] for name in networks}
    for iteration in range(2):
        before = {n: net.obs_rms.running_mean.clone() for n, net in networks.items()}
        for calls in used.values():
            calls.clear()

        data = TensorDict({}, batch_size=(STEPS, ENVS))
        for offset, name in enumerate(networks):
            data[name] = torch.randn(STEPS, ENVS, OBS) + 3 * (iteration + offset + 1)
            data[f"next_{name}"] = data[name] + 0.1
        actions, log_probs = [], []
        for observations in data["actor_obs"]:
            actions.append(alg.act(observations))
            log_probs.append(alg.actor.get_actions_log_prob(actions[-1]).detach())
        data["actions"] = torch.stack(actions)
        data["rewards"] = torch.randn(STEPS, ENVS)
        for name in ("timed_out", "terminated", "dones"):
            data[name] = torch.zeros(STEPS, ENVS, dtype=torch.bool)

        alg.update(data)

        # PPO's reference policy is the one that actually chose the actions.
        torch.testing.assert_close(
            data["old_actions_log_prob_batch"], torch.stack(log_probs)
        )
        for name, network in networks.items():
            assert len(used[name]) > alg.max_gradient_steps
            assert all(torch.equal(mean, before[name]) for mean in used[name])

            collected[name].append(data[name].reshape(-1, OBS).double())
            samples = torch.cat(collected[name])
            # Include the initial count=1, mean=0 prior.
            count = len(samples) + 1
            assert network.obs_rms.count == count
            torch.testing.assert_close(
                network.obs_rms.running_mean,
                samples.sum(0) / count,
                atol=1e-6,
                rtol=1e-6,
            )
