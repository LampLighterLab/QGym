#include "service.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <thread>

#include "unitree_api.h"

namespace {
using Request = unitree_api_msg_dds__Request_;
using Response = unitree_api_msg_dds__Response_;
using Clock = std::chrono::steady_clock;

constexpr auto kTimeout = std::chrono::seconds(3);
constexpr auto kPollInterval = std::chrono::milliseconds(2);
constexpr int kNoAnswer = -1;

constexpr int kSwitchService = 1001;
constexpr int kListServices = 1003;
constexpr int kServiceOn = 0;
constexpr int kServiceOff = 1;
constexpr int kServiceProtected = 5;
const std::vector<std::string> kTalkingServices{"vui_service", "chat_go"};

constexpr int kCheckMode = 1001;
constexpr int kSelectMode = 1002;
constexpr int kReleaseMode = 1003;

std::string field(const std::string& json, const std::string& key) {
  std::smatch match;
  const std::regex pattern("\"" + key + "\"\\s*:\\s*(?:\"([^\"]*)\"|([^,}\\s]+))");
  if (!std::regex_search(json, match, pattern)) return "";
  return match[1].matched ? match[1] : match[2];
}

int toStatus(const std::string& text) { return text.empty() ? kNoAnswer : std::stoi(text); }
}  // namespace

Service::Service(dds_entity_t participant, const std::string& name) {
  const std::string topic = "rt/api/" + name;
  const dds_entity_t request = dds_create_topic(
      participant, &unitree_api_msg_dds__Request__desc, (topic + "/request").c_str(), nullptr,
      nullptr);
  const dds_entity_t response = dds_create_topic(
      participant, &unitree_api_msg_dds__Response__desc, (topic + "/response").c_str(), nullptr,
      nullptr);
  dds_qos_t* qos = dds_create_qos();
  dds_qset_history(qos, DDS_HISTORY_KEEP_LAST, 10);
  writer_ = dds_create_writer(participant, request, nullptr, nullptr);
  reader_ = dds_create_reader(participant, response, qos, nullptr);
  dds_delete_qos(qos);
  if (writer_ < 0 || reader_ < 0) throw std::runtime_error("cannot reach service " + name);
}

bool Service::waitUntilConnected() {
  const auto deadline = Clock::now() + kTimeout;
  while (Clock::now() < deadline) {
    dds_publication_matched_status_t requests;
    dds_subscription_matched_status_t responses;
    dds_get_publication_matched_status(writer_, &requests);
    dds_get_subscription_matched_status(reader_, &responses);
    if (requests.current_count > 0 && responses.current_count > 0) return true;
    std::this_thread::sleep_for(kPollInterval);
  }
  return false;
}

Reply Service::call(int64_t api, const std::string& json) {
  if (!waitUntilConnected()) return {kNoAnswer, "not found on the network"};

  Request request{};
  request.header.identity.id = Clock::now().time_since_epoch().count();
  request.header.identity.api_id = api;
  request.parameter = const_cast<char*>(json.c_str());
  if (dds_write(writer_, &request) < 0) return {kNoAnswer, "could not send"};

  const auto deadline = Clock::now() + kTimeout;
  while (Clock::now() < deadline) {
    void* sample = nullptr;
    dds_sample_info_t info;
    if (dds_take(reader_, &sample, &info, 1, 1) == 1) {
      const auto* response = static_cast<const Response*>(sample);
      const bool ours = info.valid_data && response->header.identity.id == request.header.identity.id;
      const Reply reply = ours ? Reply{response->header.status.code, response->data} : Reply{};
      dds_return_loan(reader_, &sample, 1);
      if (ours) return reply;
    } else {
      std::this_thread::sleep_for(kPollInterval);
    }
  }
  return {kNoAnswer, "no answer"};
}

std::vector<ServiceInfo> ServiceManager::list() {
  const Reply reply = service_.call(kListServices);
  if (!reply.ok()) throw std::runtime_error("cannot list services: " + reply.data);

  std::vector<ServiceInfo> services;
  const std::regex object("\\{[^{}]*\\}");
  for (std::sregex_iterator it(reply.data.begin(), reply.data.end(), object), end; it != end; ++it) {
    const std::string text = it->str();
    const std::string isProtected = field(text, "protect");
    services.push_back({field(text, "name"), toStatus(field(text, "status")),
                        isProtected == "1" || isProtected == "true"});
  }
  return services;
}

Reply ServiceManager::turn(const std::string& name, bool on) {
  Reply reply = service_.call(
      kSwitchService, "{\"name\":\"" + name + "\",\"switch\":" + (on ? "1" : "0") + "}");
  if (!reply.ok()) return reply;
  const int status = toStatus(field(reply.data, "status"));
  if (status == kServiceProtected) return {status, "protected by Unitree"};
  if (status != (on ? kServiceOn : kServiceOff)) return {kNoAnswer, reply.data};
  return reply;
}

bool ServiceManager::silence() {
  bool silent = true;
  for (const std::string& name : kTalkingServices) {
    const Reply reply = turn(name, false);
    std::cout << name << ": " << (reply.ok() ? "off" : "NOT switched off, " + reply.data) << "\n";
    silent = silent && reply.ok();
  }
  return silent;
}

bool MotionSwitcher::isReleased() {
  const Reply reply = service_.call(kCheckMode);
  return reply.ok() && reply.data.find("\"name\"") != std::string::npos &&
         field(reply.data, "name").empty();
}

Reply MotionSwitcher::release() { return service_.call(kReleaseMode); }

Reply MotionSwitcher::select(const std::string& mode) {
  return service_.call(kSelectMode, "{\"name\":\"" + mode + "\"}");
}
