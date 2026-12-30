// The GGUF parser and the model configuration on hostile files. Every file is
// built in memory; no model is needed.
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "../src/gguf.h"
#include "../src/qwen3_config.h"
#include "gguf_writer.h"
#include "runner.h"

using namespace rkv;
using rkv::test::Bytes;
using rkv::test::error_of;
using rkv::test::GgufWriter;
using rkv::test::TinyModel;

namespace {

std::string parse_error(const std::vector<uint8_t>& image) {
  return error_of([&] { GgufFile f(image, "test"); });
}

std::vector<uint8_t> zeros(size_t n) { return std::vector<uint8_t>(n, 0); }

// One F32 tensor of 4 elements, to break in one place.
GgufWriter one_tensor() {
  GgufWriter w;
  w.u32("k", 1).tensor("t", {4}, GGML_F32, zeros(16));
  return w;
}

}  // namespace

TEST(gguf, valid_file) {
  GgufWriter w;
  w.raw("u8", 0, Bytes().pod<uint8_t>(200)).raw("i8", 1, Bytes().pod<int8_t>(-5)).raw("u16", 2, Bytes().pod<uint16_t>(65535));
  w.raw("i16", 3, Bytes().pod<int16_t>(7)).u32("u32", 4000000000u).raw("i32", 5, Bytes().pod<int32_t>(-1)).f32("f32", 1.5f);
  w.raw("bool", 7, Bytes().pod<uint8_t>(1)).str("str", "h\xc3\xa9").raw("u64", 10, Bytes().pod<uint64_t>(1ull << 40));
  w.raw("i64", 11, Bytes().pod<int64_t>(12)).raw("f64", 12, Bytes().pod<double>(2.25));
  w.strs("names", {"a", "", "ccc"}).i32s("ints", {3, -4}).strs("none", {});
  std::vector<uint8_t> data(16);
  for (int i = 0; i < 16; ++i) data[size_t(i)] = uint8_t(i);
  w.tensor("a", {4}, GGML_F32, data).tensor("b", {256, 2}, GGML_Q4_K, zeros(288)).tensor("c", {256, 1, 3}, GGML_Q6_K, zeros(630));
  w.tensor("d", {5, 2, 1, 2}, GGML_F16, zeros(40));
  const GgufFile f(w.build(), "valid");
  CHECK(f.version() == 3);
  CHECK(f.u64("u8") == 200 && f.u64("u16") == 65535 && f.u64("i16") == 7 && f.u32("u32") == 4000000000u);
  CHECK(f.u64("u64") == 1ull << 40 && f.u64("i64") == 12);
  CHECK(f.f64("f32") == 1.5 && f.f64("f64") == 2.25);
  CHECK(f.str("str") == "h\xc3\xa9");
  CHECK((f.strs("names") == std::vector<std::string>{"a", "", "ccc"}) && f.strs("none").empty());
  CHECK((f.ints("ints") == std::vector<int64_t>{3, -4}));
  CHECK(f.tensors().size() == 4 && f.find("e") == nullptr);
  CHECK(f.data(f.need("a"))[5] == 5);
  CHECK(f.need("b").nbytes == 288 && f.need("b").rows() == 2 && f.need("c").nbytes == 630 && f.need("d").nbytes == 40);
  for (const GgufTensor& t : f.tensors()) CHECK(t.offset % 32 == 0 && t.offset + t.nbytes <= f.file_size());

  // Version 2 and another alignment are fine; so is a file without tensors.
  GgufWriter v2 = one_tensor();
  v2.version = 2;
  v2.align = 64;
  v2.u32("general.alignment", 64);
  CHECK(parse_error(v2.build()).empty());
  CHECK(parse_error(GgufWriter().build()).empty());
}

// Each file is refused, for the reason given.
TEST(gguf, broken_files_are_refused) {
  struct Case {
    const char* name;
    const char* says;  // part of the message
    std::function<void(GgufWriter&)> breaks;
  };
  auto key = [](uint32_t type, Bytes v) { return [=](GgufWriter& w) { w.raw("x", type, v); }; };
  auto offset = [](uint64_t o) { return [=](GgufWriter& w) { w.tensors[0].forced = true; w.tensors[0].offset = o; }; };
  auto shape = [](uint32_t type, std::vector<uint64_t> ne) { return [=](GgufWriter& w) { w.tensors[0].type = type; w.tensors[0].ne = ne; }; };
  auto align = [](uint32_t a) { return [=](GgufWriter& w) { w.u32("general.alignment", a); }; };
  const std::vector<Case> cases = {
      // The review's findings 1 to 4.
      {"offset that wraps past 2^64", "past the end", offset(0ull - 4096)},
      {"offset that wraps by a little", "past the end", offset(0ull - 32)},
      {"shape [2^33, 2^33], 2^68 bytes", "64 bits", shape(GGML_F32, {1ull << 33, 1ull << 33})},
      {"no dimensions", "dimensions", shape(GGML_Q4_K, {})},
      {"alignment 0", "alignment", align(0)},
      // Shapes.
      {"row bytes wrap", "64 bits", shape(GGML_F32, {1ull << 62})},
      {"total bytes wrap, Q6_K", "64 bits", shape(GGML_Q6_K, {(~0ull / 256) * 256, 2})},
      {"row count wraps", "64 bits", shape(GGML_F16, {4, 1ull << 32, 1ull << 32})},
      {"a dimension of 0", "dimension of 0", shape(GGML_F32, {4, 0})},
      {"five dimensions", "dimensions", shape(GGML_F32, {1, 1, 1, 1, 4})},
      {"Q4_K row of 255", "multiple of 256", shape(GGML_Q4_K, {255})},
      {"one row too many", "past the end", shape(GGML_F32, {4, 9})},
      {"unsupported type", "unsupported type", shape(2, {32})},
      {"unknown type", "unsupported type", shape(999, {32})},
      // Offsets and alignment.
      {"unaligned offset", "multiple of the alignment", offset(4)},
      {"offset past the end", "past the end", offset(1 << 20)},
      {"alignment 12", "alignment", align(12)},
      {"alignment of the wrong type", "integer", [](GgufWriter& w) { w.f32("general.alignment", 32); }},
      // Names and keys.
      {"tensor twice", "appears twice", [](GgufWriter& w) { w.tensor("t", {4}, GGML_F32, zeros(16)); }},
      {"key twice", "appears twice", [](GgufWriter& w) { w.u32("k", 2); }},
      {"empty tensor name", "empty", [](GgufWriter& w) { w.tensors[0].name = ""; }},
      {"tensor name of 65 bytes", "at most 64", [](GgufWriter& w) { w.tensors[0].name = std::string(65, 'n'); }},
      {"control character in a name", "printable", [](GgufWriter& w) { w.tensors[0].name = "a\x1b[2J"; }},
      {"empty key", "empty", [](GgufWriter& w) { w.u32("", 1); }},
      {"key of 65536 bytes", "at most 65535", [](GgufWriter& w) { w.u32(std::string(65536, 'k'), 1); }},
      // Values.
      {"bool of 2", "bool", key(7, Bytes().pod<uint8_t>(2))},
      {"unknown value type", "unknown value type", key(13, Bytes().pod<uint32_t>(0))},
      {"string longer than the file", "truncated", key(8, Bytes().pod<uint64_t>(1ull << 40))},
      {"string length of 2^64 - 1", "truncated", key(8, Bytes().pod<uint64_t>(~0ull))},
      {"array longer than the file", "truncated", key(9, Bytes().pod<uint32_t>(4).pod<uint64_t>(1ull << 40))},
      {"array whose bytes wrap", "too long", key(9, Bytes().pod<uint32_t>(10).pod<uint64_t>(1ull << 61))},
      {"string array whose bytes wrap", "too long", key(9, Bytes().pod<uint32_t>(8).pod<uint64_t>(1ull << 61))},
      {"string array longer than the file", "truncated", key(9, Bytes().pod<uint32_t>(8).pod<uint64_t>(1ull << 40))},
      {"array of arrays", "element type", key(9, Bytes().pod<uint32_t>(9).pod<uint64_t>(1).pod<uint32_t>(4).pod<uint64_t>(0))},
      // Header.
      {"magic", "not a GGUF", [](GgufWriter& w) { w.magic = 0x46554746; }},
      {"version 1", "version", [](GgufWriter& w) { w.version = 1; }},
      {"version 4", "version", [](GgufWriter& w) { w.version = 4; }},
      {"big-endian", "big-endian", [](GgufWriter& w) { w.version = 0x03000000; }},
      {"more tensors than there are", "test:", [](GgufWriter& w) { w.extra_tensors = 1; }},
      {"2^64 - 1 tensors", "claims", [](GgufWriter& w) { w.extra_tensors = -2; }},
      {"2^64 - 1 keys", "claims", [](GgufWriter& w) { w.extra_keys = -2; }},
  };
  CHECK(parse_error(one_tensor().build()).empty());
  int refused = 0;
  for (const Case& c : cases) {
    GgufWriter w = one_tensor();
    c.breaks(w);
    const std::string e = parse_error(w.build());
    refused += !e.empty();
    CHECK_MSG(e.find(c.says) != std::string::npos, "%s: expected '%s', got '%s'", c.name, c.says, e.empty() ? "accepted" : e.c_str());
  }
  ctx.metric("broken files", double(cases.size()));
  ctx.metric("refused", refused);
}

// The review's finding 5: a getter must not reinterpret another type.
TEST(gguf, value_types_are_checked) {
  GgufWriter w;
  w.f32("f", 7.5f).u32("u", 9).str("s", "x").raw("neg", 5, Bytes().pod<int32_t>(-3)).raw("big", 10, Bytes().pod<uint64_t>(1ull << 33));
  w.raw("b", 7, Bytes().pod<uint8_t>(1)).strs("ss", {"a"}).i32s("is", {1});
  const GgufFile f(w.build(), "types");
  const std::map<std::string, std::function<void()>> wrong = {
      {"u64 of a float", [&] { f.u64("f"); }},        {"u64 of a string", [&] { f.u64("s"); }},
      {"u64 of a bool", [&] { f.u64("b"); }},         {"u64 of a negative", [&] { f.u64("neg"); }},
      {"u64 of an array", [&] { f.u64("is"); }},      {"u32 of 2^33", [&] { f.u32("big"); }},
      {"str of an integer", [&] { f.str("u"); }},     {"f64 of an integer", [&] { f.f64("u"); }},
      {"strs of integers", [&] { f.strs("is"); }},    {"ints of strings", [&] { f.ints("ss"); }},
      {"strs of a string", [&] { f.strs("s"); }},     {"a missing key", [&] { f.u64("nope"); }},
      {"a missing tensor", [&] { f.need("nope"); }},
  };
  for (const auto& [name, fn] : wrong) CHECK_MSG(!error_of(fn).empty(), "%s was accepted", name.c_str());
}

// Every prefix of a file is refused, and reads nothing outside it (the image
// is an exact heap block, so AddressSanitizer would see it).
TEST(gguf, truncated_files_are_refused) {
  GgufWriter w;
  w.u32("general.alignment", 32).str("s", "some text").strs("a", {"x", "yy"}).i32s("i", {1, 2, 3}).f32("f", 1);
  w.tensor("t", {8}, GGML_F32, zeros(32)).tensor("u", {8}, GGML_F32, zeros(32));
  const std::vector<uint8_t> all = w.build();
  size_t accepted = 0;
  for (size_t n = 0; n < all.size(); ++n) accepted += parse_error(std::vector<uint8_t>(all.begin(), all.begin() + long(n))).empty();
  ctx.metric("prefixes", double(all.size()));
  CHECK(accepted == 0);
  CHECK(parse_error(all).empty());
}

// ---- Model configuration -------------------------------------------------------------------

namespace {

std::string config_error(const GgufWriter& w) {
  return error_of([&] { read_qwen3_config(GgufFile(w.build(), "test")); });
}

TinyModel small(uint32_t layers = 1) {
  TinyModel m;
  m.layers = layers;
  m.embd = 64;
  m.heads = 1;
  m.ffn = 64;
  m.data = false;
  return m;
}

// Elements of a shape, for tensors whose data must match a changed shape.
size_t f32_bytes(const std::vector<uint64_t>& ne) {
  size_t n = 4;
  for (uint64_t d : ne) n *= d;
  return n;
}

}  // namespace

TEST(gguf, config_of_a_valid_model) {
  TinyModel m;
  m.data = false;
  const Qwen3Config c = read_qwen3_config(GgufFile(tiny_qwen3(m).build(), "tiny"));
  CHECK(c.n_layer == 2 && c.n_embd == 256 && c.n_head == 2 && c.n_kv == 1 && c.n_ff == 256 && c.n_vocab == 320);
  CHECK(c.tied_output && c.ctx_train == 4096 && c.rope_base == 1e6f);
  m.tied = false;
  CHECK(!read_qwen3_config(GgufFile(tiny_qwen3(m).build(), "tiny")).tied_output);
}

// The kernels index memory with these shapes, so a tensor that disagrees with
// the metadata in any dimension must stop the load.
TEST(gguf, tensor_shapes_must_match_the_metadata) {
  const GgufWriter good = tiny_qwen3(small());
  CHECK(config_error(good).empty());
  int changed = 0, accepted = 0;
  for (size_t i = 0; i < good.tensors.size(); ++i) {
    for (size_t d = 0; d < good.tensors[i].ne.size(); ++d) {
      for (int64_t by : {64, -64, 1}) {
        GgufWriter w = good;
        if (w.tensors[i].ne[d] <= 64 && by < 0) continue;
        w.tensors[i].ne[d] += uint64_t(by);
        w.tensors[i].data = zeros(f32_bytes(w.tensors[i].ne));
        ++changed;
        // The vocabulary is the embedding's row count: 384 rows are a valid model.
        const bool vocab = w.tensors[i].name == "token_embd.weight" && d == 1 && by != 1;
        const std::string e = config_error(w);
        accepted += e.empty();
        CHECK_MSG(e.empty() == vocab, "%s, dimension %zu %+lld: %s", w.tensors[i].name.c_str(), d, static_cast<long long>(by),
                  e.empty() ? "accepted" : e.c_str());
      }
    }
    GgufWriter extra_dim = good;
    extra_dim.tensors[i].ne.push_back(2);
    extra_dim.tensors[i].data = zeros(f32_bytes(extra_dim.tensors[i].ne));
    GgufWriter missing = good;
    missing.tensors.erase(missing.tensors.begin() + long(i));
    changed += 2;
    CHECK_MSG(!config_error(extra_dim).empty(), "%s with a third dimension was accepted", good.tensors[i].name.c_str());
    CHECK_MSG(!config_error(missing).empty(), "a model without %s was accepted", good.tensors[i].name.c_str());
  }
  ctx.metric("changed shapes", changed);
  ctx.metric("accepted (other vocabulary sizes)", accepted);
}

TEST(gguf, unsupported_models_are_refused) {
  auto with = [](const std::function<void(TinyModel&)>& change) {
    TinyModel m = small();
    change(m);
    return config_error(tiny_qwen3(m));
  };
  // Head groupings: 1 to 8 query heads per KV head run, 14B's 40/8 included.
  for (uint32_t g : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) CHECK_MSG(with([&](TinyModel& m) { m.heads = g; }).empty(), "%u query heads per KV head refused", g);
  CHECK(with([](TinyModel& m) { m.heads = 40; m.kv = 8; }).empty());
  for (uint32_t g : {9u, 16u}) CHECK_MSG(with([&](TinyModel& m) { m.heads = g; }).find("not supported") != std::string::npos, "%u query heads per KV head accepted", g);
  CHECK(!with([](TinyModel& m) { m.heads = 3; m.kv = 2; }).empty());
  CHECK(!with([](TinyModel& m) { m.embd = 96; }).empty());
  CHECK(!with([](TinyModel& m) { m.vocab = 321; }).empty());

  // Metadata.
  auto edited = [](const std::function<void(GgufWriter&)>& change) {
    GgufWriter w = tiny_qwen3(small());
    change(w);
    return config_error(w);
  };
  CHECK(!edited([](GgufWriter& w) { w.str("qwen3.rope.scaling.type", "yarn"); }).empty());
  CHECK(edited([](GgufWriter& w) { w.str("qwen3.rope.scaling.type", "none"); }).empty());
  CHECK(!edited([](GgufWriter& w) { w.tensor("blk.0.attn_q.bias", {128}, GGML_F32, zeros(512)); }).empty());
  CHECK(!edited([](GgufWriter& w) { w.find("output_norm.weight").type = GGML_F16; }).empty());

  GgufWriter other;
  other.str("general.architecture", "llama");
  CHECK(config_error(other).find("qwen3") != std::string::npos);
  GgufWriter bare;
  bare.str("general.architecture", "qwen3").u32("qwen3.block_count", 0);
  CHECK(!config_error(bare).empty());
}
