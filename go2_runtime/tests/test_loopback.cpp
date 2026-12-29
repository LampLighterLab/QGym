#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <filesystem>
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

pid_t startDaemon(const char* path, const char* policy, const std::string& folder, int domain) {
  const pid_t pid = fork();
  if (pid == 0) {
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    std::filesystem::current_path(folder);
    execl(path, path, "lo", "-p", policy, "-d", std::to_string(domain).c_str(), nullptr);
    _exit(127);
  }
  return pid;
}

void checkLog(const std::string& folder) {
  const std::filesystem::directory_iterator logs(folder + "/logs");
  const std::string log = readFile(logs->path());
  const std::string header = log.substr(0, log.find('\n'));
  CHECK(header.find("{\"policy\": \"tiny, exported by hand\"") == 0);
  for (const char* column : {"\"q\"", "\"command_q\"", "\"policy_command\"", "\"policy_next_clock\""}) {
    CHECK(header.find(column) != std::string::npos);
  }
  CHECK(log.size() > 1'000'000);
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

int exitCode(pid_t pid) {
  int status = 0;
  if (!eventually([&] { return waitpid(pid, &status, WNOHANG) == pid; }, 8s)) return -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

void checkStandingUpDuringStartIsRefused(const char* path, const char* policy,
                                         const std::string& folder) {
  constexpr int kDomain = kTestDomain + 1;
  FakeRobot robot(joinNetwork("lo", kDomain));
  robot.standUpWhenSilenced();
  CHECK(exitCode(startDaemon(path, policy, folder, kDomain)) == 1);
  CHECK(!robot.released());
}
}  // namespace

int main(int, char** argv) {
  char folder[] = "/tmp/test_loopback_XXXXXX";
  CHECK(mkdtemp(folder));
  checkStandingUpDuringStartIsRefused(argv[1], argv[2], folder);

  const pid_t daemon = startDaemon(argv[1], argv[2], folder, kTestDomain);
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
  std::this_thread::sleep_for(500ms);
  tap(Y);
  CHECK(eventually([&] { return robot.stiffness() == 20.0f; }, 20ms));
  robot.pushForward(1.0f);
  CHECK(eventually([&] { return robot.calf() > -1.0f; }, 2s));
  robot.pushForward(0.0f);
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
  for (const int signal : {SIGHUP, SIGPIPE, SIGINT, SIGTERM}) kill(daemon, signal);
  CHECK(exitCode(daemon) == 0);
  CHECK(limp());
  checkLog(folder);
  std::filesystem::remove_all(folder);

  checkServiceManager(network);
}
