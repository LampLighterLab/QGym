"""The part of a legged task that runs on the robot as well as in simulation."""

import copy

import torch

from gym.envs.base.task_skeleton import NamedQuantities, TaskSkeleton
from gym.utils.torch_quat import quat_rotate_inverse


class LeggedController(NamedQuantities):
    """Turns measurements into observations and remembers state between steps.

    A task inherits its controller, so training runs exactly what the robot runs.
    On the robot only `robot_inputs`, the names in `start_state()` and `constants`
    exist: using anything else, such as a contact force, raises AttributeError.
    """

    # Measured or commanded, new in every control step.
    robot_inputs = ["base_quat", "base_ang_vel", "dof_pos", "dof_vel", "commands"]

    # The same values as in training.
    constants = ["cfg", "dt", "scales", "gravity_vec", "default_dof_pos"]

    def start_state(self):
        """What is remembered between steps, as it is when the robot starts."""
        return {"dof_pos_target": torch.zeros_like(self.default_dof_pos)}

    def _advance_state(self):
        """Move the remembered state forward by one control step of self.dt."""

    def _update_observations(self):
        """Compute observations from the robot inputs and the remembered state."""
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.dof_pos_obs = self.dof_pos - self.default_dof_pos


class RobotStep(torch.nn.Module):
    """One control step as the robot runs it, without a simulation.

    Maps (robot inputs, state) to (joint targets, actor observations, next state).
    Constants, observation lists and scales come from the task it was trained in.
    """

    def __init__(self, task, actor, actor_cfg):
        super().__init__()
        if task.num_dof != task.num_actuators:
            raise ValueError("RobotStep needs a robot with every joint actuated")
        self.actor = actor
        self.obs = actor_cfg["obs"]
        self.actions = actor_cfg["actions"]
        self.controller = _without_simulation(task)

    def start_state(self):
        return self.controller.start_state()

    def forward(self, inputs, state):
        controller = copy.copy(self.controller)
        for name, value in {**inputs, **state}.items():
            setattr(controller, name, value.clone())

        controller._update_observations()
        obs = controller.get_states(self.obs)
        controller.set_states(self.actions, self.actor.act_inference(obs))
        joint_targets = controller.dof_pos_target + controller.default_dof_pos
        controller._advance_state()

        return joint_targets, obs, {name: getattr(controller, name) for name in state}


def _without_simulation(task):
    """The task's own controller class, holding only its constants."""
    controller_class = next(
        base for base in type(task).__mro__ if not issubclass(base, TaskSkeleton)
    )
    controller = controller_class()
    for name in controller_class.constants:
        setattr(controller, name, _for_one_robot(getattr(task, name)))
    return controller


def _for_one_robot(constant):
    if isinstance(constant, dict):
        return {name: scale.cpu().clone() for name, scale in constant.items()}
    if isinstance(constant, torch.Tensor):
        return constant[:1].cpu().clone()
    return constant
