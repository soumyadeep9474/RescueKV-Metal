// The provenance lines of result files: inputs and engine by hash, and no
// folder names.
#include <filesystem>
#include <fstream>
#include <string>

#include "../bench/machine.h"
#include "runner.h"

using namespace rkv::bench;

TEST(machine, sha256) {
  // FIPS 180-2, appendix B.
  CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST(machine, files_are_named_without_their_folder) {
  const std::string path = (std::filesystem::temp_directory_path() / "rescuekv_machine_test.txt").string();
  std::ofstream(path, std::ios::trunc) << "abc";
  const FileId id = file_id(path);
  std::filesystem::remove(path);
  CHECK(id.name == "rescuekv_machine_test.txt" && id.bytes == 3);
  CHECK(id.sha256 == sha256_hex("abc"));
  CHECK(id.describe().find('/') == std::string::npos);
  CHECK(id.describe().find(id.sha256) != std::string::npos);
}

TEST(machine, engine_id_is_stable) {
  const std::string a = engine_id();
  CHECK(a.size() == 16 && a.find_first_not_of("0123456789abcdef") == std::string::npos);
  CHECK(engine_id() == a);
}
