// Files of a test: a directory of its own, removed at the end.
#pragma once

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace rkv::test {

struct Scratch {
  std::filesystem::path dir;
  explicit Scratch(const std::string& name) : dir(std::filesystem::temp_directory_path() / ("rescuekv_" + name + "_" + std::to_string(getpid()))) {
    std::filesystem::create_directories(dir);
  }
  ~Scratch() {
    std::error_code ignore;
    std::filesystem::remove_all(dir, ignore);
  }
  std::string file(const char* name) const { return (dir / name).string(); }
};

// A GGUF image has to be a file before Metal can map it.
struct TempModel {
  std::string path;
  explicit TempModel(const std::vector<uint8_t>& image) {
    path = (std::filesystem::temp_directory_path() / "rescuekv_test_XXXXXX").string();
    const int fd = mkstemp(path.data());
    const bool ok = fd >= 0 && write(fd, image.data(), image.size()) == static_cast<ssize_t>(image.size());
    if (fd >= 0) close(fd);
    if (!ok) throw std::runtime_error("cannot write " + path);
  }
  ~TempModel() { std::remove(path.c_str()); }
  TempModel(const TempModel&) = delete;
  TempModel& operator=(const TempModel&) = delete;
};

inline std::string bytes_of(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}
inline void write_bytes(const std::string& path, const std::string& s) { std::ofstream(path, std::ios::binary | std::ios::trunc) << s; }

}  // namespace rkv::test
