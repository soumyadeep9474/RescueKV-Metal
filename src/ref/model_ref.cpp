#include "model_ref.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "../gguf.h"
#include "quant_ref.h"

namespace rkv::ref {

namespace {

float half_at(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return from_half_bits(h);
}

void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
  if (j < 4) {
    sc = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Q4_K block: d, dmin (half), scales[12], qs[128]. 8 sub-blocks of 32; sub-block
// 2j uses the low nibbles of qs[32j..32j+31], sub-block 2j+1 the high nibbles.
void dequant_q4k(const uint8_t* b, float* y) {
  const float d = half_at(b), dmin = half_at(b + 2);
  const uint8_t* sc = b + 4;
  const uint8_t* qs = b + 16;
  for (int j = 0; j < 4; ++j) {
    int s0, m0, s1, m1;
    scale_min_k4(2 * j, sc, s0, m0);
    scale_min_k4(2 * j + 1, sc, s1, m1);
    for (int l = 0; l < 32; ++l) {
      y[64 * j + l] = d * s0 * (qs[32 * j + l] & 15) - dmin * m0;
      y[64 * j + 32 + l] = d * s1 * (qs[32 * j + l] >> 4) - dmin * m1;
    }
  }
}

// Q6_K block: ql[128], qh[64], scales[16] (int8), d (half).
void dequant_q6k(const uint8_t* b, float* y) {
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
  const float d = half_at(b + 208);
  for (int h = 0; h < 2; ++h)
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = ((ql[64 * h + l] & 15) | (((qh[32 * h + l] >> 0) & 3) << 4)) - 32;
      const int q2 = ((ql[64 * h + l + 32] & 15) | (((qh[32 * h + l] >> 2) & 3) << 4)) - 32;
      const int q3 = ((ql[64 * h + l] >> 4) | (((qh[32 * h + l] >> 4) & 3) << 4)) - 32;
      const int q4 = ((ql[64 * h + l + 32] >> 4) | (((qh[32 * h + l] >> 6) & 3) << 4)) - 32;
      y[128 * h + l] = d * sc[8 * h + is + 0] * q1;
      y[128 * h + l + 32] = d * sc[8 * h + is + 2] * q2;
      y[128 * h + l + 64] = d * sc[8 * h + is + 4] * q3;
      y[128 * h + l + 96] = d * sc[8 * h + is + 6] * q4;
    }
}

}  // namespace

void dequant_row(const GgufFile& f, const GgufTensor& t, uint64_t row, float* out) {
  const uint8_t* p = f.data(t) + row * t.row_bytes();
  const uint64_t n = t.ne[0];
  switch (t.type) {
    case GGML_F32: std::memcpy(out, p, n * 4); break;
    case GGML_F16:
      for (uint64_t i = 0; i < n; ++i) out[i] = half_at(p + 2 * i);
      break;
    case GGML_Q4_K:
      for (uint64_t b = 0; b < n / 256; ++b) dequant_q4k(p + b * 144, out + b * 256);
      break;
    case GGML_Q6_K:
      for (uint64_t b = 0; b < n / 256; ++b) dequant_q6k(p + b * 210, out + b * 256);
      break;
    default: break;
  }
}

void rmsnorm(const float* x, const float* w, int n, float eps, float* out) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += double(x[i]) * x[i];
  const float r = static_cast<float>(1.0 / std::sqrt(ss / n + eps));
  for (int i = 0; i < n; ++i) out[i] = x[i] * r * w[i];
}

std::vector<float> rope_inv_freq(double base) {
  std::vector<float> f(64);
  for (int i = 0; i < 64; ++i) f[i] = static_cast<float>(1.0 / std::pow(base, (2.0 * i) / 128.0));
  return f;
}

void rope_neox(float* x, uint32_t pos, const float* inv_freq) {
  for (int i = 0; i < 64; ++i) {
    const float th = static_cast<float>(pos) * inv_freq[i];
    const double c = std::cos(double(th)), s = std::sin(double(th));
    const double a = x[i], b = x[i + 64];
    x[i] = static_cast<float>(a * c - b * s);
    x[i + 64] = static_cast<float>(b * c + a * s);
  }
}

void matvec(const GgufFile& f, const GgufTensor& w, const float* x, float* y) {
  const uint64_t rows = w.rows(), n = w.ne[0];
  const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (unsigned k = 0; k < nt; ++k)
    th.emplace_back([&, k] {
      std::vector<float> r(n);
      for (uint64_t row = k; row < rows; row += nt) {
        dequant_row(f, w, row, r.data());
        double acc = 0;
        for (uint64_t i = 0; i < n; ++i) acc += double(r[i]) * x[i];
        y[row] = static_cast<float>(acc);
      }
    });
  for (auto& t : th) t.join();
}

Qwen3Ref::Qwen3Ref(const GgufFile& file) : f(file) {
  n_layer = static_cast<uint32_t>(f.u64("qwen3.block_count"));
  n_embd = static_cast<uint32_t>(f.u64("qwen3.embedding_length"));
  n_head = static_cast<uint32_t>(f.u64("qwen3.attention.head_count"));
  n_kv = static_cast<uint32_t>(f.u64("qwen3.attention.head_count_kv"));
  head_dim = static_cast<uint32_t>(f.u64("qwen3.attention.key_length"));
  n_ff = static_cast<uint32_t>(f.u64("qwen3.feed_forward_length"));
  n_vocab = static_cast<uint32_t>(f.need("token_embd.weight").ne[1]);
  eps = static_cast<float>(f.f64("qwen3.attention.layer_norm_rms_epsilon"));
  inv_freq = rope_inv_freq(f.f64("qwen3.rope.freq_base"));
}

std::vector<float> Qwen3Ref::forward(const std::vector<int32_t>& tokens) {
  const uint32_t D = head_dim, G = n_head / n_kv;
  const size_t n = tokens.size();
  // cache[l] holds K and V for every position: [pos][n_kv][128]
  std::vector<std::vector<float>> kc(n_layer, std::vector<float>(n * n_kv * D));
  std::vector<std::vector<float>> vc(n_layer, std::vector<float>(n * n_kv * D));
  std::vector<float> x(n_embd), xn(n_embd), q(n_head * D), k(n_kv * D), v(n_kv * D), att(n_head * D),
      tmp(n_embd), g(n_ff), u(n_ff), w(std::max(n_embd, D));
  auto load = [&](const std::string& name, std::vector<float>& out) {
    const GgufTensor& t = f.need(name);
    out.resize(t.ne[0]);
    dequant_row(f, t, 0, out.data());
  };
  std::vector<float> norm_w, qn_w, kn_w;
  const GgufTensor* out_w = f.find("output.weight");
  if (!out_w) out_w = &f.need("token_embd.weight");
  for (size_t p = 0; p < n; ++p) {
    dequant_row(f, f.need("token_embd.weight"), static_cast<uint64_t>(tokens[p]), x.data());
    for (uint32_t l = 0; l < n_layer; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      load(b + "attn_norm.weight", norm_w);
      rmsnorm(x.data(), norm_w.data(), n_embd, eps, xn.data());
      matvec(f, f.need(b + "attn_q.weight"), xn.data(), q.data());
      matvec(f, f.need(b + "attn_k.weight"), xn.data(), k.data());
      matvec(f, f.need(b + "attn_v.weight"), xn.data(), v.data());
      load(b + "attn_q_norm.weight", qn_w);
      load(b + "attn_k_norm.weight", kn_w);
      for (uint32_t h = 0; h < n_head; ++h) {
        rmsnorm(&q[h * D], qn_w.data(), D, eps, w.data());
        std::memcpy(&q[h * D], w.data(), D * 4);
        rope_neox(&q[h * D], static_cast<uint32_t>(p), inv_freq.data());
      }
      for (uint32_t h = 0; h < n_kv; ++h) {
        rmsnorm(&k[h * D], kn_w.data(), D, eps, w.data());
        std::memcpy(&k[h * D], w.data(), D * 4);
        rope_neox(&k[h * D], static_cast<uint32_t>(p), inv_freq.data());
      }
      for (uint32_t i = 0; i < n_kv * D; ++i) {
        kc[l][p * n_kv * D + i] = round_to_half(k[i]);
        vc[l][p * n_kv * D + i] = round_to_half(v[i]);
      }
      for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t kvh = h / G;
        std::vector<double> s(p + 1);
        double mx = -1e300;
        for (size_t t = 0; t <= p; ++t) {
          double d = 0;
          for (uint32_t e = 0; e < D; ++e) d += double(q[h * D + e]) * kc[l][(t * n_kv + kvh) * D + e];
          s[t] = d / std::sqrt(double(D));
          mx = std::max(mx, s[t]);
        }
        double sum = 0;
        std::vector<double> acc(D, 0.0);
        for (size_t t = 0; t <= p; ++t) {
          const double e = std::exp(s[t] - mx);
          sum += e;
          for (uint32_t d = 0; d < D; ++d) acc[d] += e * vc[l][(t * n_kv + kvh) * D + d];
        }
        for (uint32_t d = 0; d < D; ++d) att[h * D + d] = static_cast<float>(acc[d] / sum);
      }
      matvec(f, f.need(b + "attn_output.weight"), att.data(), tmp.data());
      for (uint32_t i = 0; i < n_embd; ++i) x[i] += tmp[i];
      load(b + "ffn_norm.weight", norm_w);
      rmsnorm(x.data(), norm_w.data(), n_embd, eps, xn.data());
      matvec(f, f.need(b + "ffn_gate.weight"), xn.data(), g.data());
      matvec(f, f.need(b + "ffn_up.weight"), xn.data(), u.data());
      for (uint32_t i = 0; i < n_ff; ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
      matvec(f, f.need(b + "ffn_down.weight"), g.data(), tmp.data());
      for (uint32_t i = 0; i < n_embd; ++i) x[i] += tmp[i];
    }
  }
  load("output_norm.weight", norm_w);
  rmsnorm(x.data(), norm_w.data(), n_embd, eps, xn.data());
  std::vector<float> logits(out_w->rows());
  matvec(f, *out_w, xn.data(), logits.data());
  return logits;
}

}  // namespace rkv::ref
