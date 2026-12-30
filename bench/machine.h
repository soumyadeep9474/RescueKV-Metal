// What a results file says about where its numbers come from: the inputs and
// the engine by hash, and the state of the Mac while a run was timed.
#pragma once

#include <Foundation/Foundation.hpp>
#include <cstdint>
#include <string>

namespace rkv {
class GgufFile;
}

namespace rkv::bench {

std::string sha256_hex(const std::string& data);

// A file by name, size and SHA-256. Folders are left out: they say nothing
// about the content, and they often hold a user's name.
struct FileId {
  std::string name;
  uint64_t bytes = 0;
  std::string sha256;
  std::string describe() const;  // "name, N bytes, sha256 ..."
};
FileId file_id(const std::string& path);

// The model's name from its metadata and its file.
std::string describe_model(const GgufFile& f, const FileId& id);

// Hash of this program and of the shaders it loads: equal for two runs of the
// same build.
std::string engine_id();

// Conditions of a timing run: the power source (pmset), "AC Power" or
// "Battery Power"; Low Power Mode; the OS thermal state (nominal, fair,
// serious, critical).
std::string power_source();
bool low_power_mode();
std::string thermal_state();
std::string run_conditions();  // the three in one line, what KeepAwake holds, and the version of macOS

// Holds a user-initiated NSProcessInfo activity while it lives, so macOS does
// not idle-sleep in the middle of a run. With display = true it also keeps the
// display on, so the Mac stays fully awake while timing: a Mac that sleeps
// pauses the run, and in a background wake with the display off (Power Nap)
// its GPU runs at about half speed.
class KeepAwake {
 public:
  KeepAwake(const std::string& reason, bool display);
  ~KeepAwake();
  KeepAwake(const KeepAwake&) = delete;
  KeepAwake& operator=(const KeepAwake&) = delete;

 private:
  NS::Object* activity_ = nullptr;
};

}  // namespace rkv::bench
