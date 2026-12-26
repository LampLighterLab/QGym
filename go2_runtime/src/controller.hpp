#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "unitree_go.h"

using LowState = unitree_go_msg_dds__LowState_;

// Joint order everywhere: FR, FL, RR, RL, each hip, thigh, calf.
constexpr int kJoints = 12;
using Pose = std::array<float, kJoints>;

constexpr Pose kFolded{0.0f,  1.36f, -2.65f, 0.0f, 1.36f, -2.65f,
                       -0.2f, 1.36f, -2.65f, 0.2f, 1.36f, -2.65f};
constexpr Pose kStanding{0.0f, 0.67f, -1.3f, 0.0f, 0.67f, -1.3f,
                         0.0f, 0.67f, -1.3f, 0.0f, 0.67f, -1.3f};

struct JointCommand {
  Pose q{};
  float kp = 0.0f;
  float kd = 0.0f;
};

enum class Mode { Damp, Stand, Sit };
const char* name(Mode mode);

enum Button : uint16_t { A = 1 << 8, B = 1 << 9, X = 1 << 10 };
uint16_t pressedButtons(const LowState& state);

Pose jointPositions(const LowState& state);
bool isLyingDown(const LowState& state);
bool isUpright(const LowState& state);

class Controller {
 public:
  JointCommand step(const LowState& state, float dt);
  JointCommand damp();
  Mode mode() const { return mode_; }

 private:
  void enter(Mode mode, const LowState& state);
  void handleButtons(const LowState& state);
  JointCommand followPath(float dt);

  Mode mode_ = Mode::Damp;
  uint16_t previousButtons_ = 0xFFFF;
  Pose start_{};
  float elapsed_ = 0.0f;
};
