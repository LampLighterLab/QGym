#include "controller.hpp"

#include <algorithm>

namespace {
constexpr float kSegmentSeconds = 1.0f;
constexpr float kPositionKp = 60.0f;
constexpr float kPositionKd = 5.0f;
constexpr float kDampingKd = 5.0f;
constexpr float kFoldedCalf = -2.3f;
constexpr float kMinUprightness = 0.5f;

Pose interpolate(const Pose& from, const Pose& to, float progress) {
  const float blend = std::clamp(progress, 0.0f, 1.0f);
  Pose pose;
  for (int i = 0; i < kJoints; ++i) pose[i] = from[i] + blend * (to[i] - from[i]);
  return pose;
}
}  // namespace

const char* name(Mode mode) {
  switch (mode) {
    case Mode::Damp: return "damp";
    case Mode::Stand: return "stand";
    case Mode::Sit: return "sit";
  }
  return "unknown";
}

uint16_t pressedButtons(const LowState& state) {
  return static_cast<uint16_t>(state.wireless_remote[2] | state.wireless_remote[3] << 8);
}

Pose jointPositions(const LowState& state) {
  Pose pose;
  for (int i = 0; i < kJoints; ++i) pose[i] = state.motor_state[i].q;
  return pose;
}

bool isLyingDown(const LowState& state) {
  const Pose pose = jointPositions(state);
  return pose[2] < kFoldedCalf && pose[5] < kFoldedCalf && pose[8] < kFoldedCalf &&
         pose[11] < kFoldedCalf;
}

bool isUpright(const LowState& state) {
  const float x = state.imu_state.quaternion[1];
  const float y = state.imu_state.quaternion[2];
  return 1.0f - 2.0f * (x * x + y * y) > kMinUprightness;
}

JointCommand Controller::step(const LowState& state, float dt) {
  handleButtons(state);
  if (!isUpright(state)) return damp();
  if (mode_ == Mode::Damp) return damp();
  return followPath(dt);
}

JointCommand Controller::damp() {
  mode_ = Mode::Damp;
  return {Pose{}, 0.0f, kDampingKd};
}

void Controller::handleButtons(const LowState& state) {
  const uint16_t buttons = pressedButtons(state);
  const uint16_t newlyPressed = buttons & ~previousButtons_;
  previousButtons_ = buttons;

  if (buttons & X) {
    mode_ = Mode::Damp;
  } else if (newlyPressed & A && mode_ != Mode::Stand) {
    enter(Mode::Stand, state);
  } else if (newlyPressed & B && mode_ == Mode::Stand) {
    enter(Mode::Sit, state);
  }
}

void Controller::enter(Mode mode, const LowState& state) {
  mode_ = mode;
  start_ = jointPositions(state);
  elapsed_ = 0.0f;
}

JointCommand Controller::followPath(float dt) {
  elapsed_ += dt;
  const float progress = elapsed_ / kSegmentSeconds;
  const bool folding = progress < 1.0f;

  if (mode_ == Mode::Sit && !folding) return damp();

  const Pose target = folding ? interpolate(start_, kFolded, progress)
                              : interpolate(kFolded, kStanding, progress - 1.0f);
  return {target, kPositionKp, kPositionKd};
}
