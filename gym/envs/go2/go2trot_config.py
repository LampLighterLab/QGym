from gym.envs.go2.go2_config import Go2Cfg, Go2RunnerCfg


class Go2TrotCfg(Go2Cfg):
    class env(Go2Cfg.env):
        episode_length_s = 5

    class init_state(Go2Cfg.init_state):
        # Policy targets are offsets from this posture.
        default_joint_angles = {"hip": 0.0, "thigh": 0.96, "calf": -1.36}
        reset_mode = "reset_to_basic"

        root_pos_range = [
            [0.0, 0.0],  # x
            [0.0, 0.0],  # y
            [0.450, 0.50],  # z
            [0.0, 0.0],  # roll
            [0.0, 0.0],  # pitch
            [0.0, 0.0],  # yaw
        ]
        root_vel_range = [
            [-0.5, 3.0],  # x
            [-0.1, 0.1],  # y
            [-0.05, 0.05],  # z
            [0.0, 0.0],  # roll
            [0.0, 0.0],  # pitch
            [0.0, 0.0],  # yaw
        ]

    class control(Go2Cfg.control):
        stiffness = {"hip": 20.0, "thigh": 20.0, "calf": 20.0}
        damping = {"hip": 0.5, "thigh": 0.5, "calf": 0.5}
        ctrl_frequency = 50
        desired_sim_frequency = 50
        gait_freq = [1.0, 3.0]  # oscillator frequency range [Hz]
        # Cycle offsets define a trot: front-left/rear-right move together,
        # half a cycle away from front-right/rear-left.
        gait_phase_offsets = {
            "FL_foot": 0.0,
            "FR_foot": 0.5,
            "RL_foot": 0.5,
            "RR_foot": 0.0,
        }
        # Canonical order is FL, FR, RL, RR; hip, thigh, calf within each leg.
        # q_ref = default posture + amplitude * sin(phase + leg_phase).
        # The reference is rewarded, never added to the joint targets.
        # The thigh/calf amplitudes approximately preserve fore-aft foot
        # position while alternately extending the stance diagonal and
        # shortening the swing diagonal.
        gait_joint_amplitudes = 4 * [0.0, -0.15, 0.30]

    class commands(Go2Cfg.commands):
        var = 0.1  # spread around the forward speeds below [m/s]

        class ranges(Go2Cfg.commands.ranges):
            lin_vel_x = [-0.5, 0.0, 0.5, 1.0, 2.0]
            lin_vel_y = 0.5
            yaw_vel = 1.5

    class push_robots(Go2Cfg.push_robots):
        toggle = True
        interval_s = 5

    class domain_randomization(Go2Cfg.domain_randomization):
        class startup(Go2Cfg.domain_randomization.startup):
            link_mass_scale_range = [0.9, 1.2]

        class episode(Go2Cfg.domain_randomization.episode):
            scale_ranges = {
                "p_gains": [0.9, 1.1],
                "d_gains": [0.8, 1.2],
            }

    class scaling(Go2Cfg.scaling):
        # Canonical RobotLayout order is FL, FR, RL, RR, with
        # hip, thigh, calf inside each leg. Backends map native order to it.
        base_height = 0.3
        dof_pos = 4 * [1.0472, 2.53075, 0.94247]
        dof_pos_obs = dof_pos
        tau_ff = 4 * [23.7, 23.7, 45.43]


class Go2TrotRunnerCfg(Go2RunnerCfg):
    class actor(Go2RunnerCfg.actor):
        obs = Go2RunnerCfg.actor.obs + ["phase_obs", "phase_frequency"]
        add_noise = True

    class critic(Go2RunnerCfg.critic):
        obs = Go2RunnerCfg.critic.obs + ["phase_obs", "phase_frequency"]
        normalize_obs = False

        class reward(Go2RunnerCfg.critic.reward):
            class weights(Go2RunnerCfg.critic.reward.weights):
                tracking_ang_vel = 4.0
                min_base_height = 0.5
                action_rate2 = 0.05
                trot_support = 3.0
                swing_contact = 3.0
                reference_traj = 3.0

    class algorithm(Go2RunnerCfg.algorithm):
        rollout_size = 2**16
        entropy_coef = 0.001

    class runner(Go2RunnerCfg.runner):
        experiment_name = "go2trot"
