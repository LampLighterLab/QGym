#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <functional>

#include "check.hpp"
#include "fake_robot.hpp"
#include "service.hpp"

using namespace std::chrono_literals;

namespace {
constexpr int kTestDomain = 77;

bool eventually(const std::function<bool()>& condition, std::chrono::milliseconds limit) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while (std::chrono::steady_clock::now() < deadline) {
    if (condition()) return true;
    std::this_thread::sleep_for(1ms);
  }
  return false;
}

pid_t startDaemon(const char* path) {
  const pid_t pid = fork();
  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    execl(path, path, "lo", std::to_string(kTestDomain).c_str(), nullptr);
    _exit(127);
  }
  return pid;
}

void checkServiceManager(dds_entity_t network) {
  ServiceManager manager(network);
  CHECK(!manager.turn("basic_service", false).ok());
  CHECK(manager.turn("vui_service", true).ok());
  for (const ServiceInfo& service : manager.list()) {
    CHECK(service.isProtected == (service.name == "basic_service"));
    CHECK((service.status == 0) == (service.name != "chat_go"));
  }
}

int stopDaemon(pid_t pid) {
  kill(pid, SIGTERM);
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
}  // namespace

int main(int, char** argv) {
  const pid_t daemon = startDaemon(argv[1]);
  const dds_entity_t network = joinNetwork("lo", kTestDomain);
  FakeRobot robot(network);
  const auto stiff = [&] { return robot.stiffness() > 0.0f; };
  const auto limp = [&] { return robot.stiffness() == 0.0f; };
  const auto tap = [&](uint16_t button) {
    robot.press(button);
    std::this_thread::sleep_for(50ms);
    robot.press(0);
    std::this_thread::sleep_for(50ms);
  };

  robot.press(A);
  CHECK(eventually([&] { return robot.released(); }, 8s));
  CHECK(!robot.isOn("vui_service") && !robot.isOn("chat_go") && robot.isOn("basic_service"));
  std::this_thread::sleep_for(1s);
  CHECK(limp());
  robot.press(0);
  std::this_thread::sleep_for(50ms);

  tap(A);
  CHECK(eventually([&] { return robot.calf() > -1.4f; }, 4s));
  robot.press(X);
  CHECK(eventually(limp, 20ms));
  robot.press(0);

  tap(A);
  CHECK(eventually(stiff, 1s));
  robot.freezeState(true);
  CHECK(eventually(limp, 60ms));
  robot.freezeState(false);

  tap(A);
  CHECK(eventually(stiff, 1s));
  robot.tip(true);
  CHECK(eventually(limp, 20ms));
  robot.tip(false);

  tap(A);
  CHECK(eventually(stiff, 1s));
  CHECK(!robot.motorsCut());
  CHECK(robot.badChecksums() == 0);
  CHECK(stopDaemon(daemon) == 0);
  CHECK(limp());

  checkServiceManager(network);
}
