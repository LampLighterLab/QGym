#pragma once

#include <string>

#include "dds/dds.h"
#include "robot_types.hpp"

using LowCmd = unitree_go_msg_dds__LowCmd_;

dds_entity_t joinNetwork(const std::string& interface, int domain);

uint32_t checksum(const LowCmd& command);
LowCmd toLowCmd(const JointCommand& command);

class Robot {
 public:
  explicit Robot(dds_entity_t participant);
  bool receive(LowState& state);
  void send(const JointCommand& command);

 private:
  dds_entity_t reader_;
  dds_entity_t writer_;
};
