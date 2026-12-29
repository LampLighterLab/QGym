#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <thread>

#include "controller.hpp"
#include "log.hpp"
#include "policy.hpp"
#include "robot.hpp"
#include "service.hpp"

namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto kPeriod = std::chrono::nanoseconds(1s) / kMotorHz;
constexpr auto kStateTimeout = 20ms;
constexpr auto kSinkTime = 2s;
constexpr int kRealtimePriority = 80;
const std::filesystem::path kLogFolder = "logs";

std::atomic<bool> stopRequested{false};
void requestStop(int) { stopRequested = true; }

struct Options {
  std::string interface;
  std::string policyPath;
  int domain = 0;
};

Options parseOptions(int argc, char** argv) {
  Options options;
  int flag;
  while ((flag = getopt(argc, argv, "p:d:")) != -1) {
    if (flag == 'p') options.policyPath = optarg;
    if (flag == 'd') options.domain = std::stoi(optarg);
    if (flag == '?') std::exit(2);
  }
  if (optind != argc - 1) {
    std::cerr << "usage: go2d INTERFACE [-p POLICY.onnx] [-d DOMAIN]\n";
    std::exit(2);
  }
  options.interface = argv[optind];
  return options;
}

std::unique_ptr<Policy> loadPolicy(const std::string& path) {
  if (path.empty()) return nullptr;
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot read " + path);
  auto policy = std::make_unique<Policy>(std::string(std::istreambuf_iterator<char>(file), {}));
  std::cout << "policy " << policy->origin() << "\nits slowest step took "
            << policy->slowestCheckedMicros() / 1000.0f << " ms" << std::endl;
  return policy;
}

std::string newLogPath() {
  std::filesystem::create_directories(kLogFolder);
  const std::time_t now = std::time(nullptr);
  char name[32];
  std::strftime(name, sizeof(name), "%Y-%m-%d_%H-%M-%S.log", std::localtime(&now));
  return kLogFolder / name;
}

void becomeRealtime() {
  sched_param priority{};
  priority.sched_priority = kRealtimePriority;
  const bool scheduled = pthread_setschedparam(pthread_self(), SCHED_FIFO, &priority) == 0;
  const bool locked = mlockall(MCL_CURRENT | MCL_FUTURE) == 0;
  if (!scheduled || !locked) std::cerr << "warning: no real-time priority, run with sudo\n";
}

// Sends a command every cycle from construction to destruction, damping until given control.
class MotorLoop {
 public:
  MotorLoop(Robot& robot, const LowState& state, Policy* policy)
      : robot_(robot),
        controller_(policy),
        state_(state),
        log_(newLogPath(), policy ? policy->origin() : "", columns(policy)),
        thread_([this] { run(); }) {}

  ~MotorLoop() {
    running_ = false;
    thread_.join();
  }

  void takeControl() { inControl_ = true; }

  void report() {
    std::cout << name(mode_) << ", worst gap " << worstGapMicros_.exchange(0) / 1000.0 << " ms";
    if (log_.lostRows() > 0) std::cout << ", " << log_.lostRows() << " rows missing in the log";
    std::cout << std::endl;
  }

 private:
  struct Row {
    double seconds;
    uint8_t mode;
  };

  std::vector<Column> columns(const Policy* policy) const;
  void run();

  Robot& robot_;
  Controller controller_;
  LowState state_;
  JointCommand command_;
  Row row_{};
  Log log_;

  std::atomic<bool> running_{true}, inControl_{false};
  std::atomic<Mode> mode_{Mode::Damp};
  std::atomic<int64_t> worstGapMicros_{0};
  std::thread thread_;
};

std::vector<Column> MotorLoop::columns(const Policy* policy) const {
  const auto& imu = state_.imu_state;
  const auto& motor = state_.motor_state[0];
  const auto perMotor = [](const std::string& name, const auto& first) {
    return column(name, first, kJoints, sizeof(unitree_go_msg_dds__MotorState_));
  };
  std::vector<Column> columns{
      column("seconds", row_.seconds),
      column("mode", row_.mode),
      column("tick", state_.tick),
      column("quaternion", imu.quaternion[0], 4),
      column("gyroscope", imu.gyroscope[0], 3),
      column("accelerometer", imu.accelerometer[0], 3),
      column("imu_temperature", imu.temperature),
      perMotor("q", motor.q),
      perMotor("dq", motor.dq),
      perMotor("ddq", motor.ddq),
      perMotor("torque", motor.tau_est),
      perMotor("motor_temperature", motor.temperature),
      perMotor("motor_mode", motor.mode),
      perMotor("motor_lost", motor.lost),
      column("foot_force", state_.foot_force[0], 4),
      column("remote", state_.wireless_remote[0], 40),
      column("battery_percent", state_.bms_state.soc),
      column("battery_current", state_.bms_state.current),
      column("power_volts", state_.power_v),
      column("power_amperes", state_.power_a),
      column("command_q", command_.q[0], kJoints),
      column("command_kp", command_.kp[0], kJoints),
      column("command_kd", command_.kd[0], kJoints),
  };
  if (policy) {
    const std::vector<Column> ofPolicy = policy->columns();
    columns.insert(columns.end(), ofPolicy.begin(), ofPolicy.end());
  }
  return columns;
}

void MotorLoop::run() {
  becomeRealtime();
  const auto start = Clock::now();
  auto lastState = start;
  auto lastSend = start;
  auto next = start;

  while (running_) {
    const auto now = Clock::now();
    if (robot_.receive(state_)) lastState = now;
    const bool blind = now - lastState > kStateTimeout;
    const bool mayMove = inControl_ && !stopRequested && !blind;
    command_ = mayMove ? controller_.step(state_) : controller_.damp();
    robot_.send(command_);

    const auto sent = Clock::now();
    const int64_t gap = std::chrono::duration_cast<std::chrono::microseconds>(sent - lastSend).count();
    if (gap > worstGapMicros_) worstGapMicros_ = gap;
    lastSend = sent;
    mode_ = controller_.mode();

    row_ = {std::chrono::duration<double>(now - start).count(),
            static_cast<uint8_t>(controller_.mode())};
    log_.write();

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
}  // namespace

int main(int argc, char** argv) try {
  const Options options = parseOptions(argc, argv);
  const std::unique_ptr<Policy> policy = loadPolicy(options.policyPath);
  for (const int signal : {SIGINT, SIGTERM, SIGHUP, SIGPIPE}) std::signal(signal, requestStop);

  const dds_entity_t network = joinNetwork(options.interface, options.domain);
  Robot robot(network);
  waitForRobot(robot);
  ServiceManager(network).silence();  // takes seconds when a service does not answer
  const LowState state = waitForRobot(robot);
  if (!isLyingDown(state)) throw std::runtime_error("lay the robot down first");

  MotionSwitcher switcher(network);
  MotorLoop motorLoop(robot, state, policy.get());
  const bool released = stopUnitreeController(switcher);
  if (released) {
    motorLoop.takeControl();
    std::cout << "ready: A stand, B sit, X damp" << (policy ? ", Y walk" : "") << std::endl;
    while (!stopRequested) {
      std::this_thread::sleep_for(1s);
      motorLoop.report();
    }
  } else {
    std::cerr << "Unitree's controller did not stop, giving up\n";
    stopRequested = true;
  }

  std::this_thread::sleep_for(kSinkTime);
  return released ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
