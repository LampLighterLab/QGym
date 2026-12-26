#include <pthread.h>
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
#include <thread>

#include "robot.hpp"
#include "service.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto kPeriod = 2ms;
constexpr float kPeriodSeconds = 0.002f;
constexpr auto kStateTimeout = 20ms;
constexpr auto kSinkTime = 2s;
constexpr int kRealtimePriority = 80;

std::atomic<bool> stopRequested{false};
void requestStop(int) { stopRequested = true; }

struct Shared {
  std::atomic<bool> running{true};
  std::atomic<bool> inControl{false};
  std::atomic<Mode> mode{Mode::Damp};
  std::atomic<int64_t> worstGapMicros{0};
};

void becomeRealtime() {
  sched_param priority{};
  priority.sched_priority = kRealtimePriority;
  const bool scheduled = pthread_setschedparam(pthread_self(), SCHED_FIFO, &priority) == 0;
  const bool locked = mlockall(MCL_CURRENT | MCL_FUTURE) == 0;
  if (!scheduled || !locked) std::cerr << "warning: no real-time priority, run with sudo\n";
}

void runMotorLoop(Robot& robot, LowState state, Shared& shared) {
  becomeRealtime();
  Controller controller;
  auto lastState = Clock::now();
  auto lastSend = lastState;
  auto next = lastState;

  while (shared.running) {
    const auto now = Clock::now();
    if (robot.receive(state)) lastState = now;
    const bool blind = now - lastState > kStateTimeout;
    const bool mayMove = shared.inControl && !stopRequested && !blind;
    robot.send(mayMove ? controller.step(state, kPeriodSeconds) : controller.damp());

    const int64_t gap = std::chrono::duration_cast<std::chrono::microseconds>(now - lastSend).count();
    if (gap > shared.worstGapMicros) shared.worstGapMicros = gap;
    lastSend = now;
    shared.mode = controller.mode();

    next = std::max(next + kPeriod, now);
    std::this_thread::sleep_until(next);
  }
}

LowState waitForRobot(Robot& robot) {
  LowState state;
  const auto deadline = Clock::now() + 5s;
  while (!robot.receive(state)) {
    if (Clock::now() > deadline) throw std::runtime_error("no robot found on this interface");
    std::this_thread::sleep_for(1ms);
  }
  return state;
}

bool stopUnitreeController(MotionSwitcher& switcher) {
  for (int attempt = 0; attempt < 5 && !stopRequested; ++attempt) {
    if (switcher.isReleased()) return true;
    switcher.release();
    std::this_thread::sleep_for(500ms);
  }
  return switcher.isReleased();
}

void reportUntilStopped(Shared& shared) {
  while (!stopRequested) {
    std::this_thread::sleep_for(1s);
    std::cout << name(shared.mode) << ", worst gap " << shared.worstGapMicros.exchange(0) / 1000.0
              << " ms" << std::endl;
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: go2d INTERFACE [DOMAIN]\n";
    return 2;
  }
  std::signal(SIGINT, requestStop);
  std::signal(SIGTERM, requestStop);

  const dds_entity_t network = joinNetwork(argv[1], argc > 2 ? std::stoi(argv[2]) : 0);
  Robot robot(network);
  const LowState state = waitForRobot(robot);
  if (!isLyingDown(state)) throw std::runtime_error("lay the robot down first");

  ServiceManager(network).silence();

  MotionSwitcher switcher(network);
  Shared shared;
  std::thread motorLoop([&] { runMotorLoop(robot, state, shared); });

  shared.inControl = stopUnitreeController(switcher);
  if (shared.inControl) {
    std::cout << "ready: A stand, B sit, X damp" << std::endl;
    reportUntilStopped(shared);
  } else {
    std::cerr << "Unitree's controller did not stop, giving up\n";
    stopRequested = true;
  }

  std::this_thread::sleep_for(kSinkTime);
  shared.running = false;
  motorLoop.join();
  return shared.inControl ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
