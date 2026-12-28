#pragma once

#include <onnxruntime_cxx_api.h>

#include <string>
#include <vector>

#include "log.hpp"
#include "robot_types.hpp"

// A walking policy exported by QGym. docs/policy.md describes the file.
class Policy {
 public:
  // Refuses a file that go2d cannot run or that does not reproduce its recorded run.
  explicit Policy(const std::string& fileContents);
  Policy(const Policy&) = delete;

  void restart();
  JointCommand step(const LowState& state, const Sticks& sticks);

  int cyclesPerStep() const { return cyclesPerStep_; }
  float slowestCheckedMicros() const { return slowestCheckedMicros_; }
  std::string origin() const;
  std::vector<Column> columns() const;

 private:
  // ONNX Runtime reads and writes the buffers in place, so they must never move.
  struct Tensors {
    std::vector<std::string> names;
    std::vector<const char*> cNames;
    std::vector<std::vector<float>> buffers;
    std::vector<Ort::Value> values;

    void add(const std::string& name, const std::vector<int64_t>& shape);
    float* find(const std::string& name, size_t size);
  };
  struct Memory {
    std::vector<float> start;
    float* input;
    float* next;
  };

  std::string metadata(const std::string& key) const;
  std::vector<float> numbers(const std::string& key) const;
  std::vector<float> numbers(const std::string& key, size_t count) const;
  void replayRecordedRun();
  void run();

  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "go2d"};
  Ort::Session session_;
  Tensors inputs_, outputs_;
  std::vector<Memory> memories_;

  float *quaternion_, *gyroscope_, *q_, *dq_, *command_;
  float *jointTargets_, *kp_, *kd_;
  std::vector<float> commandMin_, commandMax_;
  int cyclesPerStep_;

  uint32_t steps_ = 0;
  float stepMicros_ = 0.0f;
  float slowestCheckedMicros_ = 0.0f;
};
