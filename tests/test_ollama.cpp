// Phase 3 gate: tokenizer and first greedy token against the local Ollama.
// Ollama 0.40 returns no prompt token ids (no `context`, no /api/tokenize, no
// echo), so the tokenizer check compares prompt_eval_count for every string
// and for every prefix of it that ends on a character boundary.
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "../src/allocator.h"
#include "../src/device.h"
#include "../src/gguf.h"
#include "../src/kv_cache.h"
#include "../src/qwen3.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"
#include "ollama.h"
#include "runner.h"

using namespace rkv;
using rkv::test::Json;

namespace {

Json ollama_generate(const std::string& prompt, bool logprobs) {
  const std::string body = "{\"model\":" + test::json_escape(test::model_tag()) + ",\"prompt\":" + test::json_escape(prompt) +
                           ",\"raw\":true,\"stream\":false" + (logprobs ? ",\"logprobs\":true,\"top_logprobs\":5" : "") +
                           ",\"options\":{\"temperature\":0,\"num_predict\":1,\"repeat_penalty\":1.0,\"seed\":1}}";
  return Json::parse(test::http_post("/api/generate", body));
}

const std::vector<std::string> kStrings = {
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "I'm sure you'll see they've done it; we'd agree, isn't it?",
    "DON'T SHOUT, IT'S LOUD. We'LL see.",
    "12345 67890 3.14159 1,000,000 2026-12-26",
    "Version v1.2.3-beta+exp.sha.5114f85",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
    "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }",
    "{\"key\": [1, 2, 3], \"nested\": {\"a\": null, \"b\": true}}",
    "SELECT name, COUNT(*) FROM users WHERE age >= 21 GROUP BY name;",
    "https://example.com/path/to/page?query=1&x=y#frag",
    "email: someone.name+tag@example.org",
    "Multiple   spaces    between     words",
    "   leading spaces",
    "trailing spaces   ",
    "tab\tseparated\tvalues\there",
    "line one\nline two\n\nline four\n\n\n",
    "windows\r\nline\r\nendings",
    "mixed \t \n whitespace \n\t end",
    "!!! ??? ... --- *** ### @@@",
    "a+b=c; x*y/z; (p|q)&~r; m^n%o",
    "café naïve résumé façade",
    "Straße Größe Übermaß",
    "Привет, мир! Как дела?",
    "你好，世界！今天天气很好。",
    "日本語のテキストです。カタカナも。",
    "한국어 문장입니다.",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "Emoji test 🙂🚀🎉 and 👍🏽",
    "Math: ∑ ∫ √ ∞ ≠ ≤ ≥ π θ λ",
    "Quotes “curly” ‘single’ «guillemets»",
    "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n",
    "Text with <think>reasoning</think> tags",
    "<|endoftext|>after end",
    "CamelCaseIdentifierWithNumbers123And456",
    "snake_case_identifier_with_underscores",
    "kebab-case-identifier-here",
    "UPPERCASE LOWERCASE MiXeD CaSe",
    "Numbers like 0.000123 and 1e-10 and -42 and +7",
    "Hash 0xDEADBEEF and binary 0b1010",
    "Path C:\\Users\\name\\file.txt and /usr/local/bin",
    "A sentence. Another one! A question? An exclamation!",
    "He said, \"Hello,\" and left.",
    "Parenthetical (like this) and [brackets] and {braces}",
    "Long word: antidisestablishmentarianism pneumonoultramicroscopic",
    "   \n   \n   ",
    "x",
    "The year 1999 and the year 2000; 31st of December, 23:59:59.",
};

const std::vector<std::string> kPrompts = {
    "The capital of France is",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "def fibonacci(n):\n    ",
    "Once upon a time, there was a",
    "<|im_start|>user\nName a primary color.<|im_end|>\n<|im_start|>assistant\n",
    "The quick brown fox jumps over the",
    "1, 1, 2, 3, 5, 8, 13,",
    "import numpy as",
    "<|im_start|>user\nTranslate 'thank you' to French.<|im_end|>\n<|im_start|>assistant\n",
    "The chemical symbol for gold is",
    "SELECT * FROM users WHERE",
    "In 1969, Neil Armstrong became the first person to",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n",
    "Water boils at 100 degrees",
    "for (int i = 0; i <",
    "The largest planet in our solar system is",
    "<|im_start|>user\nWhat is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n",
    "Roses are red, violets are",
    "To be or not to be, that is the",
    "<|im_start|>user\nWrite one word that rhymes with cat.<|im_end|>\n<|im_start|>assistant\n",
};

}  // namespace

TEST(ollama, tokenizer_counts) {
  const std::string path = test::model_path();
  if (path.empty()) { ctx.fail(__FILE__, __LINE__, "no model"); return; }
  GgufFile f(path);
  Tokenizer tok(f);
  int strings_ok = 0, prefix_checks = 0, prefix_bad = 0, roundtrip_bad = 0;
  for (const std::string& s : kStrings) {
    const std::vector<int32_t> ids = tok.encode(s, Specials::All);  // raw prompts, as Ollama reads them
    const int theirs = static_cast<int>(ollama_generate(s, false)["prompt_eval_count"].num);
    const bool ok = theirs == static_cast<int>(ids.size());
    strings_ok += ok;
    if (!ok) ctx.note("count differs for " + test::json_escape(s) + ": ours " + std::to_string(ids.size()) + ", Ollama " + std::to_string(theirs));
    if (tok.decode(ids) != s) { ++roundtrip_bad; ctx.note("decode(encode(s)) != s for " + test::json_escape(s)); }
    for (size_t p = 1; p < s.size(); ++p) {
      if ((static_cast<unsigned char>(s[p]) & 0xC0) == 0x80) continue;  // inside a UTF-8 character
      const std::string pre = s.substr(0, p);
      const int t = static_cast<int>(ollama_generate(pre, false)["prompt_eval_count"].num);
      ++prefix_checks;
      if (t != static_cast<int>(tok.encode(pre, Specials::All).size())) {
        ++prefix_bad;
        ctx.note("prefix count differs: " + test::json_escape(pre));
      }
    }
  }
  ctx.metric("strings whose token count matches Ollama (of 50)", strings_ok);
  ctx.metric("prefix checks", prefix_checks);
  ctx.metric("prefix checks that differ", prefix_bad);
  ctx.metric("strings where decode(encode(s)) != s", roundtrip_bad);
  CHECK(kStrings.size() == 50);
  CHECK(strings_ok == 50);
  CHECK(prefix_bad == 0);
  CHECK(roundtrip_bad == 0);
}

TEST(ollama, first_greedy_token) {
  const std::string path = test::model_path();
  if (path.empty()) { ctx.fail(__FILE__, __LINE__, "no model"); return; }
  Device dev;
  Allocator al(dev);
  GgufFile f(path);
  Qwen3 model(dev, al, f, 512);
  Tokenizer tok(f);
  std::map<std::string, int32_t> by_piece;
  for (size_t i = 0; i < tok.size(); ++i) by_piece.emplace(tok.piece(static_cast<int32_t>(i)), static_cast<int32_t>(i));
  Fp16Cache cache(dev, al, model.cfg().dims(), 1024);
  const uint32_t V = model.cfg().n_vocab;
  int match = 0;
  double worst_lp = 0;
  for (const std::string& p : kPrompts) {
    const std::vector<int32_t> ids = tok.encode(p, Specials::All);
    cache.reset();
    model.prefill(cache, ids);
    const float* lg = model.logits();
    const int32_t ours = Sampler::argmax(lg, V);
    const Json r = ollama_generate(p, true);
    const Json& lp = r["logprobs"][0];
    std::string theirs;
    for (const Json& b : lp["bytes"].arr) theirs += static_cast<char>(static_cast<int>(b.num));
    const bool same = tok.piece(ours) == theirs;
    match += same;
    auto it = by_piece.find(theirs);
    double diff = -1;
    if (it != by_piece.end()) {
      diff = std::fabs(Sampler::logprob(lg, V, it->second) - lp["logprob"].num);
      worst_lp = std::max(worst_lp, diff);
    }
    char line[400];
    std::snprintf(line, sizeof line, "%s ours %-14s Ollama %-14s |dlogprob| %.4f  prompt %s", same ? "same" : "DIFF",
                  test::json_escape(tok.piece(ours)).c_str(), test::json_escape(theirs).c_str(), diff,
                  test::json_escape(p.substr(0, 48)).c_str());
    ctx.note(line);
  }
  ctx.metric("first greedy token matches Ollama (of 20)", match);
  ctx.metric("max |logprob ours - Ollama| of Ollama's token", worst_lp);
  CHECK(kPrompts.size() == 20);
  CHECK(match >= 19);
}
