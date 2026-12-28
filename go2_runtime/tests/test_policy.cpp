#include "policy.hpp"

#include <cmath>
#include <functional>

#include "check.hpp"

namespace {
bool near(float a, float b) { return std::abs(a - b) < 1e-5f; }

LowState someState() {
  LowState state{};
  for (int i = 0; i < 4; ++i) state.imu_state.quaternion[i] = 1.0f + i;
  for (int i = 0; i < 3; ++i) state.imu_state.gyroscope[i] = 5.0f + i;
  for (int i = 0; i < kJoints; ++i) {
    state.motor_state[i].q = 0.1f * i;
    state.motor_state[i].dq = -0.3f * i;
  }
  return state;
}

// The formula in make_tiny_policy.py for someState().
float targetFor(int joint, const Sticks& command, float clock) {
  const float base[] = {0.0f, 0.335f, -0.65f};
  const float quaternion = 0.1f * 2 + 0.2f * 3 + 0.3f * 4;
  const float gyroscope = 0.01f * 5 + 0.02f * 6 + 0.03f * 7;
  return base[joint % 3] + 0.5f * 0.1f * joint - 0.1f * 0.3f * joint + quaternion + gyroscope +
         0.1f * command[0] + 0.4f * command[1] + 0.2f * command[2] + 0.01f * clock;
}

void everyValueArrivesInItsPlace(const std::string& file) {
  Policy policy(file);
  policy.restart();
  const JointCommand command = policy.step(someState(), {0.5f, 1.0f, -1.0f});
  for (int joint = 0; joint < kJoints; ++joint) {
    CHECK(near(command.q[joint], targetFor(joint, {1.0f, 0.5f, -1.5f}, 1.0f)));
    CHECK(near(command.kp[joint], 20.0f + joint));
    CHECK(near(command.kd[joint], 0.5f + 0.01f * joint));
  }
  CHECK(policy.cyclesPerStep() == 10);
}

void commandsStayInTheTrainedRange(const std::string& file) {
  Policy policy(file);
  policy.restart();
  const JointCommand backwards = policy.step(someState(), {-1.0f, 0.0f, 0.0f});
  CHECK(near(backwards.q[0], targetFor(0, {-0.5f, 0.0f, 0.0f}, 1.0f)));
  policy.restart();
  const JointCommand tooFast = policy.step(someState(), {1.5f, 0.0f, 0.0f});
  CHECK(near(tooFast.q[0], targetFor(0, {2.0f, 0.0f, 0.0f}, 1.0f)));
}

void remembersItsStateUntilRestarted(const std::string& file) {
  Policy policy(file);
  policy.restart();
  for (const float clock : {1.0f, 0.5f, 0.25f}) {
    CHECK(near(policy.step(someState(), {}).q[0], targetFor(0, {}, clock)));
  }
  policy.restart();
  CHECK(near(policy.step(someState(), {}).q[0], targetFor(0, {}, 1.0f)));
}

// Replaces text of the same length, which keeps the file readable.
std::string changed(std::string file, const std::string& from, const std::string& to) {
  CHECK(from.size() == to.size());
  const size_t place = file.find(from);
  CHECK(place != std::string::npos);
  return file.replace(place, from.size(), to);
}

void refuses(const std::string& file, const std::string& reason) {
  try {
    Policy policy(file);
  } catch (const std::exception& error) {
    if (std::string(error.what()).find(reason) == std::string::npos) std::cerr << error.what() << "\n";
    CHECK(std::string(error.what()).find(reason) != std::string::npos);
    return;
  }
  std::cerr << "accepted a file that should fail with: " << reason << "\n";
  std::exit(1);
}

std::string changedNumber(const std::string& file, const std::string& key) {
  const size_t digit = file.find_first_of("123456789", file.find(key) + key.size() + 4);
  std::string result = file;
  result[digit] = result[digit] == '9' ? '1' : '9';
  return result;
}

void refusesWhatItCannotRun(const std::string& file) {
  refuses(changed(file, "\x06" "format\x12\x01" "1", "\x06" "format\x12\x01" "2"), "format is 2");
  refuses(changed(file, "FR_hip_joint FR_thigh", "FL_hip_joint FR_thigh"), "motor order");
  refuses(changed(file, "\x12\x02" "50", "\x12\x02" "60"), "rate");
  refuses(changed(file, "start.clock", "start.cloak"), "start.clock");
  refuses(changed(file, "command_max", "command_mix"), "command_max");
  refuses(changedNumber(file, "check.joint_targets"), "off by");
  refuses(changedNumber(file, "check.dq"), "off by");
  refuses(file.substr(0, file.size() / 2), "");
}
}  // namespace

int main(int, char** argv) {
  const std::string file = readFile(argv[1]);
  everyValueArrivesInItsPlace(file);
  commandsStayInTheTrainedRange(file);
  remembersItsStateUntilRestarted(file);
  refusesWhatItCannotRun(file);
}
