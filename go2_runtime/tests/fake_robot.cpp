#include "fake_robot.hpp"

#include <algorithm>
#include <cstring>

namespace {
constexpr auto kPeriod = std::chrono::milliseconds(2);
constexpr auto kMotorTimeout = std::chrono::milliseconds(20);
constexpr float kResponsePerStep = 0.1f;

template <typename Description>
dds_entity_t topic(dds_entity_t participant, const Description& description, const char* name) {
  return dds_create_topic(participant, &description, name, nullptr, nullptr);
}

dds_entity_t requests(dds_entity_t participant, const char* name) {
  return dds_create_reader(participant, topic(participant, unitree_api_msg_dds__Request__desc, name),
                           nullptr, nullptr);
}

dds_entity_t responses(dds_entity_t participant, const char* name) {
  return dds_create_writer(participant, topic(participant, unitree_api_msg_dds__Response__desc, name),
                           nullptr, nullptr);
}
}  // namespace

FakeRobot::FakeRobot(dds_entity_t participant) {
  for (const char* name : {"basic_service", "mcf", "vui_service", "chat_go"}) serviceOn_[name] = true;
  commands_ = dds_create_reader(
      participant, topic(participant, unitree_go_msg_dds__LowCmd__desc, "rt/lowcmd"), nullptr, nullptr);
  states_ = dds_create_writer(
      participant, topic(participant, unitree_go_msg_dds__LowState__desc, "rt/lowstate"), nullptr, nullptr);
  motionRequests_ = requests(participant, "rt/api/motion_switcher/request");
  motionResponses_ = responses(participant, "rt/api/motion_switcher/response");
  serviceRequests_ = requests(participant, "rt/api/robot_state/request");
  serviceResponses_ = responses(participant, "rt/api/robot_state/response");
  thread_ = std::thread([this] { run(); });
}

FakeRobot::~FakeRobot() {
  running_ = false;
  thread_.join();
}

void FakeRobot::run() {
  auto next = Clock::now();
  while (running_) {
    receiveCommand();
    moveJoints();
    if (!frozen_) publishState();
    answer(motionRequests_, motionResponses_, true);
    answer(serviceRequests_, serviceResponses_, false);
    std::this_thread::sleep_until(next += kPeriod);
  }
}

void FakeRobot::receiveCommand() {
  LowCmd received;
  std::memset(&received, 0, sizeof(received));
  void* sample = &received;
  dds_sample_info_t info;
  const auto now = Clock::now();
  if (dds_take(commands_, &sample, &info, 1, 1) == 1 && info.valid_data) {
    if (checksum(received) != received.crc) {
      ++badChecksums_;
      return;
    }
    command_ = received;
    lastCommand_ = now;
  }
  if (released_ && now - lastCommand_ > kMotorTimeout) motorsCut_ = true;
}

void FakeRobot::moveJoints() {
  const bool powered = released_ && !motorsCut_;
  stiffness_ = powered ? command_.motor_cmd[0].kp : 0.0f;
  if (stiffness_ > 0.0f) {
    for (int i = 0; i < kJoints; ++i) {
      joints_[i] += kResponsePerStep * (command_.motor_cmd[i].q - joints_[i]);
    }
  }
  calf_ = joints_[2];
}

void FakeRobot::publishState() {
  LowState state{};
  state.imu_state.quaternion[0] = tipped_ ? 0.0f : 1.0f;
  state.imu_state.quaternion[1] = tipped_ ? 1.0f : 0.0f;
  for (int i = 0; i < kJoints; ++i) state.motor_state[i].q = joints_[i];
  state.wireless_remote[2] = buttons_ & 0xFF;
  state.wireless_remote[3] = buttons_ >> 8;
  const float stick = leftStickY_;
  std::memcpy(state.wireless_remote + 20, &stick, sizeof(stick));
  dds_write(states_, &state);
}

void FakeRobot::answer(dds_entity_t reader, dds_entity_t writer, bool isMotionSwitcher) {
  void* sample = nullptr;
  dds_sample_info_t info;
  if (dds_take(reader, &sample, &info, 1, 1) != 1) return;
  if (info.valid_data) {
    const auto* request = static_cast<const unitree_api_msg_dds__Request_*>(sample);
    const int64_t api = request->header.identity.api_id;
    std::string data =
        isMotionSwitcher ? answerMotionSwitcher(api) : answerServiceManager(api, request->parameter);
    unitree_api_msg_dds__Response_ response{};
    response.header.identity = request->header.identity;
    response.data = data.data();
    dds_write(writer, &response);
  }
  dds_return_loan(reader, &sample, 1);
}

std::string FakeRobot::answerMotionSwitcher(int64_t api) {
  if (api == 1003) {
    lastCommand_ = std::max(lastCommand_, Clock::now() - kPeriod);
    released_ = true;
  }
  return released_ ? R"({"form":"0","name":""})" : R"({"form":"0","name":"mcf"})";
}

std::string FakeRobot::answerServiceManager(int64_t api, const std::string& parameter) {
  if (api == 1001) {
    if (parameter.find("\"basic_service\"") != std::string::npos) return R"({"status":5})";
    const bool on = parameter.find("\"switch\":1") != std::string::npos;
    for (auto& [name, state] : serviceOn_) {
      if (parameter.find("\"" + name + "\"") != std::string::npos) state = on;
    }
    if (!on && standsUpWhenSilenced_) joints_ = kStanding;
    return on ? R"({"status":0})" : R"({"status":1})";
  }
  std::string list = "[";
  for (const auto& [name, on] : serviceOn_) {
    list += (list.size() > 1 ? "," : "") + std::string(R"({"name":")") + name + R"(","protect":)" +
            (name == "basic_service" ? "1" : "0") + R"(,"status":)" + (on ? "0" : "1") + "}";
  }
  return list + "]";
}
