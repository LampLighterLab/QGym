#include "controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "policy.hpp"

namespace {
constexpr int kCyclesPerSegment = kMotorHz;  // one second
constexpr int kHaltCycles = kMotorHz;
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

float remoteFloat(const LowState& state, int offset) {
  float value;
  std::memcpy(&value, state.wireless_remote + offset, sizeof(value));
  return value;
}

bool isFinite(const Pose& pose) {
  return std::all_of(pose.begin(), pose.end(), [](float value) { return std::isfinite(value); });
}
}  // namespace

const char* name(Mode mode) {
  switch (mode) {
    case Mode::Damp: return "damp";
    case Mode::Stand: return "stand";
    case Mode::Sit: return "sit";
    case Mode::Walk: return "walk";
    case Mode::Halt: return "halt";
  }
  return "unknown";
}

uint16_t pressedButtons(const LowState& state) {
  return static_cast<uint16_t>(state.wireless_remote[2] | state.wireless_remote[3] << 8);
}

Sticks stickPositions(const LowState& state) {
  return {remoteFloat(state, 20), -remoteFloat(state, 4), -remoteFloat(state, 8)};
}

Pose uniform(float value) {
  Pose pose;
  pose.fill(value);
  return pose;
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

JointCommand Controller::step(const LowState& state) {
  handleButtons(state);
  if (mode_ == Mode::Damp || !isUpright(state)) return damp();
  if (mode_ == Mode::Halt && cyclesInMode_ == kHaltCycles) {
    follow(Mode::Stand, {jointPositions(state), kStanding, kStanding});
  }
  ++cyclesInMode_;
  return mode_ == Mode::Walk || mode_ == Mode::Halt ? walk(state) : followPath();
}

JointCommand Controller::damp() {
  mode_ = Mode::Damp;
  return {Pose{}, Pose{}, uniform(kDampingKd)};
}

void Controller::handleButtons(const LowState& state) {
  const uint16_t buttons = pressedButtons(state);
  const uint16_t newlyPressed = buttons & ~previousButtons_;
  previousButtons_ = buttons;

  if (buttons & X) {
    mode_ = Mode::Damp;
  } else if (newlyPressed & A && mode_ == Mode::Walk) {
    enter(Mode::Halt);
  } else if (newlyPressed & A && (mode_ == Mode::Damp || mode_ == Mode::Sit)) {
    follow(Mode::Stand, {jointPositions(state), kFolded, kStanding});
  } else if (newlyPressed & B && mode_ == Mode::Stand) {
    follow(Mode::Sit, {jointPositions(state), kFolded, kFolded});
  } else if (newlyPressed & Y && hasRisen() && policy_) {
    startWalking();
  }
}

void Controller::enter(Mode mode) {
  mode_ = mode;
  cyclesInMode_ = 0;
}

void Controller::follow(Mode mode, const std::array<Pose, 3>& path) {
  path_ = path;
  enter(mode);
}

void Controller::startWalking() {
  policy_->restart();
  cyclesToPolicyStep_ = 0;
  enter(Mode::Walk);
}

bool Controller::hasRisen() const {
  return mode_ == Mode::Stand && cyclesInMode_ >= 2 * kCyclesPerSegment;
}

JointCommand Controller::followPath() {
  const float progress = static_cast<float>(cyclesInMode_) / kCyclesPerSegment;
  if (mode_ == Mode::Sit && progress >= 1.0f) return damp();

  const Pose target = progress < 1.0f ? interpolate(path_[0], path_[1], progress)
                                      : interpolate(path_[1], path_[2], progress - 1.0f);
  return {target, uniform(kPositionKp), uniform(kPositionKd)};
}

JointCommand Controller::walk(const LowState& state) {
  if (cyclesToPolicyStep_ == 0) {
    const Sticks sticks = mode_ == Mode::Walk ? stickPositions(state) : Sticks{};
    walkCommand_ = policy_->step(state, sticks);
    cyclesToPolicyStep_ = policy_->cyclesPerStep();
  }
  --cyclesToPolicyStep_;
  const bool usable =
      isFinite(walkCommand_.q) && isFinite(walkCommand_.kp) && isFinite(walkCommand_.kd);
  return usable ? walkCommand_ : damp();
}
