#include <cmath>

#include "check.hpp"
#include "controller.hpp"
#include "robot.hpp"

namespace {
constexpr float kDt = 0.002f;

LowState robotAt(const Pose& pose) {
  LowState state{};
  state.imu_state.quaternion[0] = 1.0f;
  for (int i = 0; i < kJoints; ++i) state.motor_state[i].q = pose[i];
  return state;
}

void press(LowState& state, uint16_t buttons) { state.wireless_remote[3] = buttons >> 8; }

JointCommand run(Controller& controller, LowState& state, float seconds) {
  JointCommand command;
  for (float t = 0; t < seconds; t += kDt) {
    command = controller.step(state, kDt);
    if (command.kp > 0) {
      for (int i = 0; i < kJoints; ++i) state.motor_state[i].q = command.q[i];
    }
  }
  return command;
}

Controller standing(LowState& state) {
  Controller controller;
  controller.step(state, kDt);
  press(state, A);
  run(controller, state, 2.5f);
  press(state, 0);
  CHECK(controller.mode() == Mode::Stand);
  return controller;
}

void staysLimpUntilAsked() {
  LowState state = robotAt(kFolded);
  Controller controller;
  const JointCommand command = run(controller, state, 1.0f);
  CHECK(controller.mode() == Mode::Damp);
  CHECK(command.kp == 0.0f && command.kd > 0.0f);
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
  controller.step(state, kDt);
  press(state, A);

  Pose previous = splayed;
  JointCommand command;
  for (float t = 0; t < 2.5f; t += kDt) {
    command = controller.step(state, kDt);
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
  CHECK(controller.step(state, kDt).kp == 0.0f);
}

void fallingOverDampsAndStaysDamped() {
  LowState state = robotAt(kFolded);
  Controller controller = standing(state);
  state.imu_state.quaternion[0] = state.imu_state.quaternion[1] = std::sqrt(0.5f);
  CHECK(controller.step(state, kDt).kp == 0.0f);
  state.imu_state.quaternion[0] = 1.0f;
  state.imu_state.quaternion[1] = 0.0f;
  run(controller, state, 1.0f);
  CHECK(controller.mode() == Mode::Damp);
}

void checksumMatchesUnitreeSdk() {
  JointCommand command{kStanding, 60.0f, 5.0f};
  CHECK(toLowCmd(command).crc == 0x48DEA1F7);
}
}  // namespace

int main() {
  staysLimpUntilAsked();
  ignoresButtonHeldSinceStart();
  standsWithoutJumps();
  sitsThenDamps();
  dampButtonWinsAtOnce();
  fallingOverDampsAndStaysDamped();
  checksumMatchesUnitreeSdk();
}
