---
name: q2-rl-development
description: Change Q2 observations, rewards, commands, PPO2, SAC, networks, storage, normalization, or runners, or judge a training-quality claim. Use for learning/ and for reward or observation code in tasks.
---

# Q2 RL Development

Read the task's runner config, then the runner and algorithm that it names. The tree also
holds old and experimental ones.

## Rewards

- Before coding, write down the input that gives the best reward. `_sqrdexp(error)` peaks
  at zero, so give it an error, never a raw quantity.
- Average over joints, so that weights carry over between robots.
- Test the best value, sign, scale and shape before training.

## Training loop

- The order is step, rewards, `env.randomize_commands_and_pushes()`, next observation,
  resets. An action is then graded on the command that the policy saw. Every new training
  loop needs that call; playback and evaluation must not make it.
- Observations are divided by `cfg.scaling`, actions multiplied by it.
- Noise belongs in rollouts only. Update normalizers once per rollout, freeze them while
  optimizing, and save them with the policy.
- `rollout_size` is the number of samples per update and, with `num_envs`, sets the time
  horizon. `batch_size` is the optimizer's minibatch. Keep both horizon and samples equal
  when comparing two runs.
- Discounts come from horizons in seconds, so they change with the control frequency.

## Is it better?

1. Say what should improve and by how much, before running.
2. Train the same seeds before and after, at least three each. Compare survival,
   tracking error, effort and gait measures, not only the total reward.
3. Report the spread between seeds. A difference inside it is not a result.
4. When it is clearly better, make it the only path. Do not leave a flag.
5. Keep tuning, algorithm changes and refactors in separate commits.
