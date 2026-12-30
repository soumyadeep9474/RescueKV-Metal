#include "chat.h"

#include "error.h"
#include "tokenizer.h"

namespace rkv {

namespace {

int32_t control(const Tokenizer& tok, const char* name) {
  const int32_t t = tok.id(name);
  if (t < 0 || !tok.is_control(t)) fatal(std::string("the vocabulary has no control token ") + name + "; use --raw");
  return t;
}

void append(std::vector<int32_t>& to, const std::vector<int32_t>& ids) { to.insert(to.end(), ids.begin(), ids.end()); }

}  // namespace

std::vector<int32_t> open_turn(const Tokenizer& tok, const std::string& role, const std::string& text) {
  std::vector<int32_t> ids = {control(tok, "<|im_start|>")};
  // The role line and the text are one run of text for the pre-tokenizer.
  append(ids, tok.encode(role + "\n" + text, Specials::UserDefined));
  return ids;
}

std::vector<int32_t> close_turn(const Tokenizer& tok) {
  std::vector<int32_t> ids = {control(tok, "<|im_end|>")};
  append(ids, tok.encode("\n", Specials::None));
  return ids;
}

std::vector<int32_t> encode_chat(const Tokenizer& tok, const std::string& system, const std::string& user) {
  std::vector<int32_t> ids;
  auto turn = [&](const char* role, const std::string& text) {
    append(ids, open_turn(tok, role, text));
    append(ids, close_turn(tok));
  };
  if (!system.empty()) turn("system", system);
  turn("user", user);
  append(ids, open_turn(tok, "assistant", ""));
  return ids;
}

std::vector<int32_t> Conversation::say(const std::string& user) {
  if (!started_) {
    started_ = true;
    return encode_chat(tok_, system_, user);
  }
  std::vector<int32_t> ids = close_turn(tok_);
  append(ids, encode_chat(tok_, "", user));
  return ids;
}

}  // namespace rkv
