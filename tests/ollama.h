// Test-only access to the local Ollama server (the correctness oracle) and
// to the test model. Never used by the engine at run time.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace rkv::test {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  const Json& operator[](const std::string& key) const;  // Null when missing
  const Json& operator[](size_t i) const;
  bool null() const { return type == Null; }
  static Json parse(const std::string& text);
};

std::string json_escape(const std::string& s);

// POST to http://127.0.0.1:<port><path>; port from RESCUEKV_OLLAMA_PORT or 11434.
std::string http_post(const std::string& path, const std::string& body);

// The model under test: RESCUEKV_GGUF, or the GGUF behind the Ollama tag in
// RESCUEKV_TAG (default qwen3:4b-instruct-2507-q4_K_M).
std::string model_tag();
std::string model_path();

}  // namespace rkv::test
