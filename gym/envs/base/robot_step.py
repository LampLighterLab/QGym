import copy

import torch

HOOKS = ("_post_decimation_step", "_pre_decimation_step")


def on_robot(hook):
    hook.on_robot = True
    return hook


class RobotStep(torch.nn.Module):
    def __init__(self, task, actor, actor_cfg):
        super().__init__()
        if task.num_dof != task.num_actuators:
            raise ValueError("RobotStep needs a robot with every joint actuated")
        self.actor = actor
        self.obs = actor_cfg["obs"]
        self.actions = actor_cfg["actions"]
        self.start = task.robot_start
        self.marked = _marked_hooks(type(task))
        self.robot = object.__new__(type(task))
        for name in task.robot_constants:
            setattr(self.robot, name, _for_one_robot(getattr(task, name)))

    def start_state(self):
        return {name: value.clone() for name, value in self.start.items()}

    def forward(self, inputs, state):
        robot = copy.copy(self.robot)
        sensors = {name: value for name, value in inputs.items() if name != "commands"}
        for name, value in {**sensors, **state}.items():
            setattr(robot, name, value.clone())

        if "_post_decimation_step" in self.marked:
            robot._post_decimation_step()
        # Training also changes the commands after this hook.
        robot.commands = inputs["commands"].clone()
        obs = robot.get_states(self.obs)
        robot.set_states(self.actions, self.actor.act_inference(obs))
        if "_pre_decimation_step" in self.marked:
            robot._pre_decimation_step()

        joint_targets = robot.dof_pos_target + robot.default_dof_pos
        return joint_targets, obs, {name: getattr(robot, name) for name in state}


def _marked_hooks(task_class):
    marked = {
        name
        for name in dir(task_class)
        if getattr(getattr(task_class, name), "on_robot", False)
    }
    if unsupported := marked.difference(HOOKS):
        raise ValueError(
            f"go2d cannot run {', '.join(sorted(unsupported))} yet, only "
            f"{' and '.join(HOOKS)}"
        )
    return marked


def _for_one_robot(constant):
    if isinstance(constant, dict):
        return {name: scale.cpu().clone() for name, scale in constant.items()}
    if isinstance(constant, torch.Tensor):
        return constant[:1].cpu().clone()
    return constant
