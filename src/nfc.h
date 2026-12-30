// Unicode normalization form C (UAX #15), which the reference tokenizer of
// Qwen2 and Qwen3 applies to its input.
#pragma once

#include <string>

namespace rkv {

// The text in NFC. Bytes that are not valid UTF-8 are kept as they are and
// nothing composes across them.
std::string nfc(const std::string& text);

}  // namespace rkv
