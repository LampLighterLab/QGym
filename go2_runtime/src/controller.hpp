#pragma once

#include <array>
#include <cstdint>

#include "robot_types.hpp"

class Policy;

constexpr Pose kFolded{0.0f,  1.36f, -2.65f, 0.0f, 1.36f, -2.65f,
                       -0.2f, 1.36f, -2.65f, 0.2f, 1.36f, -2.65f};
constexpr Pose kStanding{0.0f, 0.67f, -1.3f, 0.0f, 0.67f, -1.3f,
                         0.0f, 0.67f, -1.3f, 0.0f, 0.67f, -1.3f};

// Halt: the policy brakes before the robot stands still.
enum class Mode : uint8_t { Damp, Stand, Sit, Walk, Halt };
const char* name(Mode mode);

enum Button : uint16_t { A = 1 << 8, B = 1 << 9, X = 1 << 10, Y = 1 << 11 };
uint16_t pressedButtons(const LowState& state);
Sticks stickPositions(const LowState& state);

Pose uniform(float value);
Pose jointPositions(const LowState& state);
bool isLyingDown(const LowState& state);
bool isUpright(const LowState& state);

// Call step() once per motor cycle.
class Controller {
 public:
  explicit Controller(Policy* policy = nullptr) : policy_(policy) {}
  JointCommand step(const LowState& state);
  JointCommand damp();
  Mode mode() const { return mode_; }

 private:
  void handleButtons(const LowState& state);
  void enter(Mode mode);
  void follow(Mode mode, const std::array<Pose, 3>& path);
  void startWalking();
  bool hasRisen() const;
  JointCommand followPath();
  JointCommand walk(const LowState& state);

  Policy* policy_;
  Mode mode_ = Mode::Damp;
  int cyclesInMode_ = 0;
  int cyclesToPolicyStep_ = 0;
  uint16_t previousButtons_ = 0xFFFF;
  std::array<Pose, 3> path_{};
  JointCommand walkCommand_;
};
