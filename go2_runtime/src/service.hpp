#pragma once

#include <string>
#include <vector>

#include "dds/dds.h"

struct Reply {
  int code;
  std::string data;
  bool ok() const { return code == 0; }
};

// One of Unitree's request/response services on the robot's main computer.
class Service {
 public:
  Service(dds_entity_t participant, const std::string& name);
  Reply call(int64_t api, const std::string& json = "{}");

 private:
  bool waitUntilConnected();

  dds_entity_t reader_;
  dds_entity_t writer_;
};

struct ServiceInfo {
  std::string name;
  int status;
  bool isProtected;
};

class ServiceManager {
 public:
  explicit ServiceManager(dds_entity_t participant) : service_(participant, "robot_state") {}
  std::vector<ServiceInfo> list();
  Reply turn(const std::string& name, bool on);
  bool silence();

 private:
  Service service_;
};

class MotionSwitcher {
 public:
  explicit MotionSwitcher(dds_entity_t participant) : service_(participant, "motion_switcher") {}
  bool isReleased();
  Reply release();
  Reply select(const std::string& mode);

 private:
  Service service_;
};
