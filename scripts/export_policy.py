"""Export a trained Go2 policy to the one file that go2_runtime runs.

Usage:
    uv run scripts/export_policy.py --task go2trot
    uv run scripts/export_policy.py --task go2trot --load_run Dec26_14-27-04_ \
                                    --checkpoint 500

The controller and settings come from the copy of gym/envs that training saved
with the run, so later edits cannot change what an older policy does.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import subprocess

import torch

import gym.envs  # noqa: F401
from gym import GYM_ROOT_DIR
from gym.utils.helpers import select_model, select_run, set_seed
from gym.utils.original_cfg import (
    load_original_cfgs_from_run,
    original_cfg_source_dir,
    original_task_from_run,
)
from gym.utils.policy_file import Go2Policy, record_run, write_policy_file
from gym.utils.task_registry import select_backend, task_registry


def get_export_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument(
        "--experiment_name",
        help="Checkpoint root under logs/ (default: task config value)",
    )
    parser.add_argument(
        "--load_run", default=-1, help="Run directory (default: latest)"
    )
    parser.add_argument(
        "--checkpoint", type=int, default=-1, help="Iteration (default: latest)"
    )
    parser.add_argument(
        "--current_code",
        action="store_true",
        help="Use today's controller for a run saved before controllers existed.",
    )
    parser.add_argument(
        "--output", type=Path, help="default: policy_<iteration>.onnx in the run"
    )
    return parser.parse_args(argv)


@contextmanager
def trained_task(task_name, run_dir, current_code):
    """Yield the task class and configs that a run was trained with."""
    if current_code:
        task_class = task_registry.get_task_class(task_name)
        yield task_class, *load_original_cfgs_from_run(task_name, run_dir)
        return
    saved = original_cfg_source_dir(run_dir) / "base" / "legged_controller.py"
    if not saved.is_file():
        raise SystemExit(
            f"{run_dir.name} was trained before tasks had a separate controller. "
            "If the task still behaves as it did then, add --current_code."
        )
    with original_task_from_run(task_name, run_dir) as task:
        yield task


def export(args):
    experiment = args.experiment_name
    if experiment is None:
        experiment = task_registry.train_cfgs[args.task].runner.experiment_name
    root = Path(GYM_ROOT_DIR) / "logs" / experiment
    run_dir = Path(select_run(str(root), args.load_run))
    checkpoint = run_dir / select_model(str(run_dir), args.checkpoint)

    with trained_task(args.task, run_dir, args.current_code) as task_parts:
        task_class, env_cfg, train_cfg = task_parts
        # Inside this block these come from the run as well.
        from gym.envs.base.domain_randomization import (
            apply_domain_randomization_override,
        )
        from gym.envs.base.legged_controller import RobotStep

        env_cfg.env.num_envs = 1
        env_cfg.seed = train_cfg.seed = 1
        env_cfg.push_robots.toggle = False
        env_cfg.commands.resampling_time = 9999
        env_cfg.init_state.reset_mode = "reset_to_basic"
        apply_domain_randomization_override(env_cfg, "off")
        train_cfg.runner.device = "cpu"
        train_cfg.runner.resume = False
        train_cfg.logging.enable_local_saving = False
        task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
        task_registry.set_log_dir_name(train_cfg)
        set_seed(env_cfg.seed)

        backend = select_backend("mujoco")
        try:
            task = task_class(env_cfg, "cpu", True, backend)
            runner = task_registry.make_alg_runner(task, train_cfg)
            runner.load(str(checkpoint), load_optimizer=False)
            runner.switch_to_eval()
            actor, actor_cfg = runner.alg.actor, runner.actor_cfg

            policy = Go2Policy(RobotStep(task, actor, actor_cfg), task)
            recorded = record_run(policy, task, actor, actor_cfg)
            output = args.output or run_dir / f"policy_{runner.it}.onnx"
            provenance = {
                "task": args.task,
                "checkpoint": str(checkpoint.relative_to(GYM_ROOT_DIR)),
                "controller": "today's code" if args.current_code else "saved with run",
                "commit": _commit(),
                "exported": datetime.now().isoformat(timespec="seconds"),
            }
            error = write_policy_file(
                output, policy, task, actor_cfg, recorded, provenance
            )
        finally:
            backend.close()
    print(f"Wrote {output}\nLargest joint error in the recorded run: {error:.1e} rad")
    return output


def _commit():
    command = ["git", "describe", "--always", "--dirty"]
    return subprocess.check_output(command, cwd=GYM_ROOT_DIR, text=True).strip()


if __name__ == "__main__":
    with torch.no_grad():
        export(get_export_args())
