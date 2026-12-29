#include "policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>

namespace {
const std::string kFormat = "1";
const std::string kMotors =
    "FR_hip_joint FR_thigh_joint FR_calf_joint FL_hip_joint FL_thigh_joint FL_calf_joint "
    "RR_hip_joint RR_thigh_joint RR_calf_joint RL_hip_joint RL_thigh_joint RL_calf_joint";
const std::map<std::string, size_t> kSensors{
    {"quaternion", 4}, {"gyroscope", 3}, {"q", kJoints}, {"dq", kJoints}, {"command", 3}};
constexpr float kTolerance = 1e-3f;

[[noreturn]] void refuse(const std::string& reason) {
  throw std::runtime_error("cannot use this policy: " + reason);
}

Ort::SessionOptions singleThreaded() {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  return options;
}

Pose toPose(const float* values) {
  Pose pose;
  std::copy_n(values, kJoints, pose.begin());
  return pose;
}
}  // namespace

void Policy::Tensors::add(const std::string& name, const std::vector<int64_t>& shape) {
  int64_t size = 1;
  for (const int64_t length : shape) size *= std::max<int64_t>(length, 0);
  if (size == 0) refuse(name + " has no fixed size");
  names.push_back(name);
  buffers.emplace_back(size);
  static const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  values.push_back(Ort::Value::CreateTensor<float>(memory, buffers.back().data(), size,
                                                   shape.data(), shape.size()));
}

float* Policy::Tensors::find(const std::string& name, size_t size) {
  const auto found = std::find(names.begin(), names.end(), name);
  if (found == names.end()) refuse("it has no " + name);
  std::vector<float>& buffer = buffers[found - names.begin()];
  if (buffer.size() != size) refuse(name + " has the wrong size");
  return buffer.data();
}

Policy::Policy(const std::string& fileContents)
    : session_(env_, fileContents.data(), fileContents.size(), singleThreaded()) {
  if (metadata("format") != kFormat) refuse("its format is " + metadata("format"));
  if (metadata("motors") != kMotors) refuse("its motor order is " + metadata("motors"));

  const auto shapeOf = [](const Ort::TypeInfo& info) {
    return info.GetTensorTypeAndShapeInfo().GetShape();
  };
  const auto inputNames = session_.GetInputNames();
  const auto outputNames = session_.GetOutputNames();
  for (size_t i = 0; i < inputNames.size(); ++i) {
    inputs_.add(inputNames[i], shapeOf(session_.GetInputTypeInfo(i)));
  }
  for (size_t i = 0; i < outputNames.size(); ++i) {
    outputs_.add(outputNames[i], shapeOf(session_.GetOutputTypeInfo(i)));
  }
  for (Tensors* tensors : {&inputs_, &outputs_}) {
    for (const std::string& name : tensors->names) tensors->cNames.push_back(name.c_str());
  }

  quaternion_ = inputs_.find("quaternion", 4);
  gyroscope_ = inputs_.find("gyroscope", 3);
  q_ = inputs_.find("q", kJoints);
  dq_ = inputs_.find("dq", kJoints);
  command_ = inputs_.find("command", 3);
  jointTargets_ = outputs_.find("joint_targets", kJoints);
  kp_ = outputs_.find("kp", kJoints);
  kd_ = outputs_.find("kd", kJoints);
  for (size_t i = 0; i < inputs_.names.size(); ++i) {
    const std::string& name = inputs_.names[i];
    if (kSensors.count(name)) continue;
    const size_t size = inputs_.buffers[i].size();
    memories_.push_back({numbers("start." + name, size), inputs_.buffers[i].data(),
                         outputs_.find("next_" + name, size)});
  }

  commandMin_ = numbers("command_min", 3);
  commandMax_ = numbers("command_max", 3);
  const float rate = numbers("rate_hz", 1)[0];
  if (!(rate > 0.0f) || std::fmod(kMotorHz, rate) != 0.0f) {
    refuse("its rate does not divide " + std::to_string(kMotorHz) + " Hz");
  }
  cyclesPerStep_ = static_cast<int>(kMotorHz / rate);

  replayRecordedRun();
}

std::string Policy::metadata(const std::string& key) const {
  Ort::AllocatorWithDefaultOptions allocator;
  const auto value =
      session_.GetModelMetadata().LookupCustomMetadataMapAllocated(key.c_str(), allocator);
  if (!value) refuse("it does not say its " + key);
  return value.get();
}

std::vector<float> Policy::numbers(const std::string& key) const {
  std::istringstream text(metadata(key));
  return {std::istream_iterator<float>(text), {}};
}

std::vector<float> Policy::numbers(const std::string& key, size_t count) const {
  const std::vector<float> values = numbers(key);
  if (values.size() != count) refuse(key + " has the wrong size");
  return values;
}

std::string Policy::origin() const {
  return metadata("checkpoint") + ", exported " + metadata("exported");
}

void Policy::restart() {
  for (const Memory& memory : memories_) {
    std::copy(memory.start.begin(), memory.start.end(), memory.next);
  }
}

JointCommand Policy::step(const LowState& state, const Sticks& sticks) {
  std::copy_n(state.imu_state.quaternion, 4, quaternion_);
  std::copy_n(state.imu_state.gyroscope, 3, gyroscope_);
  for (int i = 0; i < kJoints; ++i) {
    q_[i] = state.motor_state[i].q;
    dq_[i] = state.motor_state[i].dq;
  }
  for (int i = 0; i < 3; ++i) {
    const float fullStick = sticks[i] > 0.0f ? commandMax_[i] : -commandMin_[i];
    command_[i] = std::clamp(sticks[i] * fullStick, commandMin_[i], commandMax_[i]);
  }
  run();
  ++steps_;
  return {toPose(jointTargets_), toPose(kp_), toPose(kd_)};
}

void Policy::run() {
  // Copied before the step, not after it, so that the log shows what the step used.
  for (const Memory& memory : memories_) {
    std::copy_n(memory.next, memory.start.size(), memory.input);
  }
  const auto start = std::chrono::steady_clock::now();
  session_.Run(Ort::RunOptions{nullptr}, inputs_.cNames.data(), inputs_.values.data(),
               inputs_.values.size(), outputs_.cNames.data(), outputs_.values.data(),
               outputs_.values.size());
  stepMicros_ = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - start)
                    .count();
}

void Policy::replayRecordedRun() {
  const std::vector<float> expected = numbers("check.joint_targets");
  const size_t steps = expected.size() / kJoints;
  if (steps == 0) refuse("it has no recorded run");

  std::map<std::string, std::vector<float>> recorded;
  for (const auto& [name, size] : kSensors) {
    recorded[name] = numbers("check." + name, steps * size);
  }

  restart();
  for (size_t step = 0; step < steps; ++step) {
    for (const auto& [name, size] : kSensors) {
      std::copy_n(&recorded[name][step * size], size, inputs_.find(name, size));
    }
    run();
    slowestCheckedMicros_ = std::max(slowestCheckedMicros_, stepMicros_);
    for (int joint = 0; joint < kJoints; ++joint) {
      const float error = std::abs(jointTargets_[joint] - expected[step * kJoints + joint]);
      if (!(error <= kTolerance)) {
        refuse("it is off by " + std::to_string(error) + " rad in its recorded run");
      }
    }
  }
}

std::vector<Column> Policy::columns() const {
  std::vector<Column> columns{column("policy_steps", steps_), column("policy_micros", stepMicros_)};
  for (const Tensors* tensors : {&inputs_, &outputs_}) {
    for (size_t i = 0; i < tensors->names.size(); ++i) {
      const std::vector<float>& buffer = tensors->buffers[i];
      columns.push_back(column("policy_" + tensors->names[i], buffer[0], buffer.size()));
    }
  }
  return columns;
}
