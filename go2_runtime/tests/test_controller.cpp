#include "controller.hpp"

#include <cmath>
#include <cstring>
#include <limits>

#include "check.hpp"
#include "policy.hpp"
#include "robot.hpp"

namespace {
constexpr float kPolicyKp = 20.0f;
constexpr int kLeftX = 4, kRightX = 8, kLeftY = 20;

LowState robotAt(const Pose& pose) {
  LowState state{};
  state.imu_state.quaternion[0] = 1.0f;
  for (int i = 0; i < kJoints; ++i) state.motor_state[i].q = pose[i];
  return state;
}

void press(LowState& state, uint16_t buttons) { state.wireless_remote[3] = buttons >> 8; }

void pushStick(LowState& state, int offset, float value) {
  std::memcpy(state.wireless_remote + offset, &value, sizeof(value));
}

JointCommand run(Controller& controller, LowState& state, float seconds) {
  JointCommand command;
  for (int cycle = 0; cycle < seconds * kMotorHz; ++cycle) {
    command = controller.step(state);
    if (command.kp[0] > 0) {
      for (int i = 0; i < kJoints; ++i) state.motor_state[i].q = command.q[i];
    }
  }
  return command;
}

Controller standing(LowState& state, Policy* policy = nullptr) {
  Controller controller(policy);
  controller.step(state);
  press(state, A);
  run(controller, state, 2.5f);
  press(state, 0);
  CHECK(controller.mode() == Mode::Stand);
  return controller;
}

Controller walking(LowState& state, Policy& policy) {
  Controller controller = standing(state, &policy);
  press(state, Y);
  CHECK(controller.step(state).kp[0] == kPolicyKp);
  press(state, 0);
  CHECK(controller.mode() == Mode::Walk);
  return controller;
}

void staysLimpUntilAsked() {
  LowState state = robotAt(kFolded);
  Controller controller;
  const JointCommand command = run(controller, state, 1.0f);
  CHECK(controller.mode() == Mode::Damp);
  CHECK(command.kp == Pose{} && command.kd[0] > 0.0f);
}

void ignoresButtonHeldSinceStart() {
  LowState state = robotAt(kFolded);
  press(state, A);
  Controller controller;
  run(controller, state, 1.0f);
  CHECK(controller.mode() == Mode::Damp);
}

void standsWithoutJumps() {
  Pose splayed = kFolded;
  splayed[0] = 0.5f;
  LowState state = robotAt(splayed);
  Controller controller;
  controller.step(state);
  press(state, A);

  Pose previous = splayed;
  JointCommand command;
  for (int cycle = 0; cycle < 2.5f * kMotorHz; ++cycle) {
    command = controller.step(state);
    for (int i = 0; i < kJoints; ++i) CHECK(std::abs(command.q[i] - previous[i]) < 0.005f);
    previous = command.q;
  }
  CHECK(command.q == kStanding);
}

void sitsThenDamps() {
  LowState state = robotAt(kFolded);
  Controller controller = standing(state);
  press(state, B);
  run(controller, state, 1.5f);
  CHECK(controller.mode() == Mode::Damp);
  CHECK(isLyingDown(state));
}

void dampButtonWinsAtOnce() {
  LowState state = robotAt(kFolded);
  Controller controller = standing(state);
  press(state, A | X);
  CHECK(controller.step(state).kp == Pose{});
}

void fallingOverDampsAndStaysDamped() {
  LowState state = robotAt(kFolded);
  Controller controller = standing(state);
  state.imu_state.quaternion[0] = state.imu_state.quaternion[1] = std::sqrt(0.5f);
  CHECK(controller.step(state).kp == Pose{});
  state.imu_state.quaternion[0] = 1.0f;
  state.imu_state.quaternion[1] = 0.0f;
  run(controller, state, 1.0f);
  CHECK(controller.mode() == Mode::Damp);
}

void walksOnlyAfterStandingUp(Policy& policy) {
  LowState state = robotAt(kFolded);
  Controller controller(&policy);
  controller.step(state);
  press(state, Y);
  controller.step(state);
  CHECK(controller.mode() == Mode::Damp);
  press(state, A);
  run(controller, state, 1.0f);
  press(state, Y);
  controller.step(state);
  CHECK(controller.mode() == Mode::Stand);
}

void needsAPolicyToWalk() {
  LowState state = robotAt(kFolded);
  Controller controller = standing(state);
  press(state, Y);
  controller.step(state);
  CHECK(controller.mode() == Mode::Stand);
}

void stepsThePolicyAtItsOwnRate(Policy& policy) {
  LowState state = robotAt(kFolded);
  Controller controller = walking(state, policy);
  const Pose first = controller.step(state).q;
  for (int i = 0; i < kJoints; ++i) state.motor_state[i].q += 1.0f;
  for (int cycle = 2; cycle < policy.cyclesPerStep(); ++cycle) {
    CHECK(controller.step(state).q == first);
  }
  CHECK(controller.step(state).q[0] > first[0] + 0.4f);
}

void startsThePolicyAfreshEveryTime(Policy& policy) {
  LowState state = robotAt(kFolded);
  Pose first[2];
  for (Pose& pose : first) {
    Controller controller = walking(state, policy);
    pose = controller.step(state).q;
    run(controller, state, 0.5f);
    state = robotAt(kFolded);
  }
  CHECK(first[0] == first[1]);
}

void sticksSteerThePolicy(Policy& policy) {
  LowState state = robotAt(kStanding);
  pushStick(state, kLeftY, 0.1f);
  pushStick(state, kLeftX, 0.2f);
  pushStick(state, kRightX, 0.3f);
  CHECK((stickPositions(state) == Sticks{0.1f, -0.2f, -0.3f}));

  state = robotAt(kFolded);
  Controller controller = walking(state, policy);
  const float still = run(controller, state, 1.0f).q[2];
  pushStick(state, kLeftY, 1.0f);
  CHECK(run(controller, state, 1.0f).q[2] > still + 0.3f);
}

void brakesBeforeStandingStill(Policy& policy) {
  LowState state = robotAt(kFolded);
  Controller controller = walking(state, policy);
  const Pose slow = run(controller, state, 1.0f).q;
  pushStick(state, kLeftY, 1.0f);
  run(controller, state, 1.0f);
  press(state, A);
  const JointCommand braked = run(controller, state, 0.99f);
  CHECK(controller.mode() == Mode::Halt && braked.kp[0] == kPolicyKp);
  CHECK(std::abs(braked.q[2] - slow[2]) < 0.01f);

  for (int cycle = 0; cycle < 1.5f * kMotorHz; ++cycle) {
    CHECK(controller.step(state).q[2] > kStanding[2] - 0.05f);
  }
  CHECK(controller.mode() == Mode::Stand);
  CHECK(controller.step(state).q == kStanding);
}

void dampButtonStopsWalking(Policy& policy) {
  LowState state = robotAt(kFolded);
  Controller controller = walking(state, policy);
  press(state, X);
  CHECK(controller.step(state).kp == Pose{});
}

void unusableTargetsDamp(Policy& policy) {
  LowState state = robotAt(kFolded);
  Controller controller = walking(state, policy);
  state.imu_state.gyroscope[0] = std::numeric_limits<float>::quiet_NaN();
  JointCommand command;
  for (int cycle = 0; cycle < policy.cyclesPerStep(); ++cycle) command = controller.step(state);
  CHECK(command.kp == Pose{} && command.q == Pose{});
  CHECK(controller.mode() == Mode::Damp);
}

void checksumMatchesUnitreeSdk() {
  const JointCommand command{kStanding, uniform(60.0f), uniform(5.0f)};
  CHECK(toLowCmd(command).crc == 0x48DEA1F7);
}
}  // namespace

int main(int, char** argv) {
  staysLimpUntilAsked();
  ignoresButtonHeldSinceStart();
  standsWithoutJumps();
  sitsThenDamps();
  dampButtonWinsAtOnce();
  fallingOverDampsAndStaysDamped();
  needsAPolicyToWalk();
  checksumMatchesUnitreeSdk();

  Policy policy(readFile(argv[1]));
  walksOnlyAfterStandingUp(policy);
  stepsThePolicyAtItsOwnRate(policy);
  startsThePolicyAfreshEveryTime(policy);
  sticksSteerThePolicy(policy);
  brakesBeforeStandingStill(policy);
  dampButtonStopsWalking(policy);
  unusableTargetsDamp(policy);
}
