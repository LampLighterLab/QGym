#pragma once

#include <atomic>
#include <chrono>
#include <map>
#include <string>
#include <thread>

#include "controller.hpp"
#include "robot.hpp"
#include "unitree_api.h"

// Stands in for the Go2's main computer. Like the reported behaviour of the real one, it ignores
// commands until Unitree's controller is released, then cuts the motors for good after a 20 ms gap.
class FakeRobot {
 public:
  explicit FakeRobot(dds_entity_t participant);
  ~FakeRobot();

  void press(uint16_t buttons) { buttons_ = buttons; }
  void pushForward(float amount) { leftStickY_ = amount; }
  void tip(bool over) { tipped_ = over; }
  void freezeState(bool frozen) { frozen_ = frozen; }
  void standUpWhenSilenced() { standsUpWhenSilenced_ = true; }

  bool released() const { return released_; }
  bool motorsCut() const { return motorsCut_; }
  int badChecksums() const { return badChecksums_; }
  float stiffness() const { return stiffness_; }
  float calf() const { return calf_; }
  bool isOn(const std::string& service) const { return serviceOn_.at(service); }

 private:
  using Clock = std::chrono::steady_clock;

  void run();
  void receiveCommand();
  void moveJoints();
  void publishState();
  void answer(dds_entity_t reader, dds_entity_t writer, bool isMotionSwitcher);
  std::string answerMotionSwitcher(int64_t api);
  std::string answerServiceManager(int64_t api, const std::string& parameter);

  dds_entity_t commands_, states_;
  dds_entity_t motionRequests_, motionResponses_, serviceRequests_, serviceResponses_;

  LowCmd command_{};
  Pose joints_ = kFolded;
  Clock::time_point lastCommand_{};
  std::map<std::string, std::atomic<bool>> serviceOn_;

  std::atomic<uint16_t> buttons_{0};
  std::atomic<bool> tipped_{false}, frozen_{false}, released_{false}, motorsCut_{false};
  std::atomic<bool> standsUpWhenSilenced_{false};
  std::atomic<int> badChecksums_{0};
  std::atomic<float> stiffness_{0.0f}, calf_{kFolded[2]}, leftStickY_{0.0f};
  std::atomic<bool> running_{true};
  std::thread thread_;
};
