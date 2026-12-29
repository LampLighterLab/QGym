#pragma once

#include <array>

#include "unitree_go.h"

using LowState = unitree_go_msg_dds__LowState_;

constexpr int kMotorHz = 500;

// Joint order everywhere: FR, FL, RR, RL, each hip, thigh, calf.
constexpr int kJoints = 12;
using Pose = std::array<float, kJoints>;

struct JointCommand {
  Pose q{};
  Pose kp{};
  Pose kd{};
};

// Forward, left and turn left, each from -1 to 1.
using Sticks = std::array<float, 3>;
