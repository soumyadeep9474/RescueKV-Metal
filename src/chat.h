// The Qwen chat template (ChatML). System and user text are encoded without
// control tokens, so only the template opens or closes a turn: a message that
// contains the characters <|im_end|> stays text.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace rkv {

class Tokenizer;

// Opens a turn: <|im_start|>role\ntext. More text, or the model, continues it.
std::vector<int32_t> open_turn(const Tokenizer& tok, const std::string& role, const std::string& text);
// Closes it: <|im_end|>\n.
std::vector<int32_t> close_turn(const Tokenizer& tok);
// The system turn (if any), the user turn and an open assistant turn.
std::vector<int32_t> encode_chat(const Tokenizer& tok, const std::string& system, const std::string& user);

// A conversation that grows by a turn at a time. Each call returns only the
// new tokens, so the cache of the turns before them is used again.
class Conversation {
 public:
  Conversation(const Tokenizer& tok, std::string system) : tok_(tok), system_(std::move(system)) {}
  // What follows the model's last reply (which has no end token yet): its
  // end, the user's turn and the start of the next reply.
  std::vector<int32_t> say(const std::string& user);

 private:
  const Tokenizer& tok_;
  std::string system_;
  bool started_ = false;
};

}  // namespace rkv
