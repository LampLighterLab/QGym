#include "robot.hpp"

#include <cstring>
#include <stdexcept>

namespace {
constexpr uint8_t kLowLevel = 0xFF;
constexpr uint8_t kServoMode = 0x01;
constexpr int kMotorSlots = 20;

static_assert(sizeof(LowCmd) == 812, "the robot checks a CRC over this exact layout");

dds_entity_t require(dds_entity_t entity, const char* what) {
  if (entity < 0) throw std::runtime_error(std::string(what) + ": " + dds_strretcode(-entity));
  return entity;
}
}  // namespace

dds_entity_t joinNetwork(const std::string& interface, int domain) {
  const std::string config =
      "<CycloneDDS><Domain Id=\"any\"><General><Interfaces><NetworkInterface name=\"" + interface +
      "\"/></Interfaces></General></Domain></CycloneDDS>";
  require(dds_create_domain(domain, config.c_str()), "cannot use this network interface");
  return require(dds_create_participant(domain, nullptr, nullptr), "cannot join the network");
}

uint32_t checksum(const LowCmd& command) {
  uint32_t words[sizeof(LowCmd) / 4];
  std::memcpy(words, &command, sizeof(LowCmd));

  uint32_t crc = 0xFFFFFFFF;
  for (size_t i = 0; i + 1 < sizeof(LowCmd) / 4; ++i) {
    for (uint32_t bit = 1u << 31; bit != 0; bit >>= 1) {
      const bool carry = crc & 0x80000000;
      crc <<= 1;
      if (carry) crc ^= 0x04C11DB7;
      if (words[i] & bit) crc ^= 0x04C11DB7;
    }
  }
  return crc;
}

LowCmd toLowCmd(const JointCommand& command) {
  LowCmd message;
  std::memset(&message, 0, sizeof(message));  // the CRC also covers the padding bytes
  message.head[0] = 0xFE;
  message.head[1] = 0xEF;
  message.level_flag = kLowLevel;
  for (int i = 0; i < kMotorSlots; ++i) message.motor_cmd[i].mode = kServoMode;
  for (int i = 0; i < kJoints; ++i) {
    message.motor_cmd[i].q = command.q[i];
    message.motor_cmd[i].kp = command.kp[i];
    message.motor_cmd[i].kd = command.kd[i];
  }
  message.crc = checksum(message);
  return message;
}

Robot::Robot(dds_entity_t participant) {
  const dds_entity_t stateTopic =
      require(dds_create_topic(participant, &unitree_go_msg_dds__LowState__desc, "rt/lowstate",
                               nullptr, nullptr),
              "lowstate topic");
  const dds_entity_t commandTopic =
      require(dds_create_topic(participant, &unitree_go_msg_dds__LowCmd__desc, "rt/lowcmd",
                               nullptr, nullptr),
              "lowcmd topic");
  reader_ = require(dds_create_reader(participant, stateTopic, nullptr, nullptr), "lowstate reader");
  writer_ = require(dds_create_writer(participant, commandTopic, nullptr, nullptr), "lowcmd writer");
}

bool Robot::receive(LowState& state) {
  void* sample = &state;
  dds_sample_info_t info;
  return dds_take(reader_, &sample, &info, 1, 1) == 1 && info.valid_data;
}

void Robot::send(const JointCommand& command) {
  const LowCmd message = toLowCmd(command);
  dds_write(writer_, &message);
}
