#pragma once

#include <atomic>
#include <cstdint>
#include <fstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

// Values that stay at the same place in memory and are saved in every row.
struct Column {
  std::string name;
  std::string numpyType;
  const char* source;
  size_t size;
  int count;
  size_t stride;
};

template <typename T>
Column column(const std::string& name, const T& first, int count = 1, size_t stride = sizeof(T)) {
  static_assert(std::is_arithmetic_v<T>);
  const char kind = std::is_floating_point_v<T> ? 'f' : std::is_signed_v<T> ? 'i' : 'u';
  return {name,      std::string("<") + kind + std::to_string(sizeof(T)),
          reinterpret_cast<const char*>(&first), sizeof(T), count, stride};
}

// Saves rows to a file from its own thread, so that write() never waits for the disk.
// tools/read_log.py reads the file.
class Log {
 public:
  Log(const std::string& path, const std::string& policy, std::vector<Column> columns);
  ~Log();
  void write();
  int64_t lostRows() const { return lost_; }

 private:
  void saveUntilStopped();
  void save();
  char* row(uint64_t index);

  std::ofstream file_;
  std::vector<Column> columns_;
  size_t rowSize_ = 0;
  std::vector<char> rows_;
  std::atomic<uint64_t> written_{0}, saved_{0};
  std::atomic<int64_t> lost_{0};
  std::atomic<bool> running_{true};
  std::thread thread_;
};
