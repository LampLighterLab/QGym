#include "log.hpp"

#include <chrono>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {
constexpr uint64_t kBufferedRows = 4096;
constexpr auto kSaveInterval = std::chrono::milliseconds(50);

std::string header(const std::string& policy, const std::vector<Column>& columns) {
  std::ostringstream json;
  json << "{\"policy\": " << std::quoted(policy) << ", \"columns\": [";
  for (size_t i = 0; i < columns.size(); ++i) {
    const Column& column = columns[i];
    json << (i > 0 ? ", " : "") << "[" << std::quoted(column.name) << ", "
         << std::quoted(column.numpyType) << ", " << column.count << "]";
  }
  json << "]}\n";
  return json.str();
}
}  // namespace

Log::Log(const std::string& path, const std::string& policy, std::vector<Column> columns)
    : file_(path, std::ios::binary), columns_(std::move(columns)) {
  for (const Column& column : columns_) rowSize_ += column.size * column.count;
  rows_.resize(kBufferedRows * rowSize_);
  file_ << header(policy, columns_) << std::flush;
  if (!file_) throw std::runtime_error("cannot write " + path);
  thread_ = std::thread([this] { saveUntilStopped(); });
}

Log::~Log() {
  running_ = false;
  thread_.join();
}

void Log::write() {
  const uint64_t index = written_.load(std::memory_order_relaxed);
  if (index - saved_.load(std::memory_order_acquire) == kBufferedRows) {
    ++lost_;
    return;
  }
  char* out = row(index);
  for (const Column& column : columns_) {
    for (int i = 0; i < column.count; ++i, out += column.size) {
      std::memcpy(out, column.source + i * column.stride, column.size);
    }
  }
  written_.store(index + 1, std::memory_order_release);
}

void Log::saveUntilStopped() {
  while (running_) {
    std::this_thread::sleep_for(kSaveInterval);
    save();
  }
  save();
}

void Log::save() {
  const uint64_t end = written_.load(std::memory_order_acquire);
  for (uint64_t index = saved_; index != end; ++index) {
    if (!file_.write(row(index), rowSize_)) ++lost_;
    saved_.store(index + 1, std::memory_order_release);
  }
  file_.flush();
}

char* Log::row(uint64_t index) { return &rows_[index % kBufferedRows * rowSize_]; }
