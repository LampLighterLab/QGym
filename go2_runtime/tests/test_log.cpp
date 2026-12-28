#include "log.hpp"

#include <sys/resource.h>
#include <unistd.h>

#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>

#include "check.hpp"

namespace {
struct Motor {
  uint8_t mode;
  float q;
};

void savesEveryRowInOrder(const std::string& path) {
  uint32_t tick = 0;
  Motor motors[2]{};
  {
    Log log(path, "a \"quoted\" name",
            {column("tick", tick), column("q", motors[0].q, 2, sizeof(Motor))});
    for (; tick < 1000; ++tick) {
      motors[0].q = tick + 0.25f;
      motors[1].q = tick + 0.5f;
      log.write();
    }
    CHECK(log.lostRows() == 0);
  }

  const std::string file = readFile(path);
  const std::string header =
      "{\"policy\": \"a \\\"quoted\\\" name\", "
      "\"columns\": [[\"tick\", \"<u4\", 1], [\"q\", \"<f4\", 2]]}\n";
  constexpr size_t kRowSize = 12;
  CHECK(file.substr(0, header.size()) == header);
  CHECK(file.size() == header.size() + 1000 * kRowSize);
  for (uint32_t row = 0; row < 1000; ++row) {
    const char* start = file.data() + header.size() + row * kRowSize;
    uint32_t savedTick;
    float savedQ[2];
    std::memcpy(&savedTick, start, 4);
    std::memcpy(savedQ, start + 4, 8);
    CHECK(savedTick == row && savedQ[0] == row + 0.25f && savedQ[1] == row + 0.5f);
  }
}

void countsRowsThatDoNotFit(const std::string& path) {
  const float value = 0.0f;
  Log log(path, "", {column("value", value)});
  for (int i = 0; i < 1'000'000; ++i) log.write();
  CHECK(log.lostRows() > 0);
}

void countsRowsTheDiskRefuses(const std::string& path) {
  std::signal(SIGXFSZ, SIG_IGN);
  const rlimit limit{100'000, RLIM_INFINITY};
  setrlimit(RLIMIT_FSIZE, &limit);
  const double value = 0.0;
  Log log(path, "", {column("value", value)});
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (log.lostRows() == 0) {
    CHECK(std::chrono::steady_clock::now() < deadline);
    for (int i = 0; i < 1000; ++i) log.write();
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
  }
}

void refusesAPathItCannotWrite() {
  const float value = 0.0f;
  bool refused = false;
  try {
    Log log("/no/such/folder/file.log", "", {column("value", value)});
  } catch (const std::exception&) {
    refused = true;
  }
  CHECK(refused);
}
}  // namespace

int main() {
  const std::string path =
      std::filesystem::temp_directory_path() / ("test_log_" + std::to_string(getpid()));
  savesEveryRowInOrder(path);
  countsRowsThatDoNotFit(path);
  refusesAPathItCannotWrite();
  countsRowsTheDiskRefuses(path);
  std::filesystem::remove(path);
}
