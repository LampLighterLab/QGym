#include <iomanip>
#include <iostream>

#include "robot.hpp"
#include "service.hpp"

namespace {
constexpr int kRobotDomain = 0;

int usage() {
  std::cerr << "usage: go2ctl INTERFACE COMMAND\n"
               "  services        list Unitree's services on the robot\n"
               "  quiet           switch off the voice and chat services\n"
               "  on|off NAME...  switch services by name\n"
               "  release         stop Unitree's walking controller\n"
               "  restore         start Unitree's walking controller again\n";
  return 2;
}

int report(const std::string& what, const Reply& reply) {
  std::cout << what << ": " << (reply.ok() ? "ok" : "failed, " + reply.data) << "\n";
  return reply.ok() ? 0 : 1;
}

int listServices(ServiceManager& manager) {
  for (const ServiceInfo& service : manager.list()) {
    std::cout << std::left << std::setw(24) << service.name << std::setw(6)
              << (service.status == 0 ? "on" : "off") << (service.isProtected ? "protected" : "")
              << "\n";
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) return usage();
  const dds_entity_t network = joinNetwork(argv[1], kRobotDomain);
  const std::string command = argv[2];

  if (command == "release") return report(command, MotionSwitcher(network).release());
  if (command == "restore") return report(command, MotionSwitcher(network).select("mcf"));

  ServiceManager manager(network);
  if (command == "services") return listServices(manager);
  if (command == "quiet") return manager.silence() ? 0 : 1;
  if ((command == "on" || command == "off") && argc > 3) {
    int failures = 0;
    for (int i = 3; i < argc; ++i) failures += report(argv[i], manager.turn(argv[i], command == "on"));
    return failures == 0 ? 0 : 1;
  }
  return usage();
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
