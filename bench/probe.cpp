// rescuekv_probe: the phase-4 probe.
//
//   rescuekv_probe stats --model GGUF --text FILE [--tokens 8192] [--out DIR]
//     Prefills one prompt on the FP16 cache, dumps K and V of every layer,
//     and measures per layer and stream: top-4 energy share, norm spread,
//     relative and absolute error of affine, uniform and Lloyd-Max
//     quantizers with and without rotation, and the change in attention
//     output when only K, only V, or both are quantized.
//
//   rescuekv_probe ppl --model GGUF --text FILE --name NAME [--tokens 32768] [--chunk 32]
//                     [--profiles fp16,k3-v3-norot-l2-2.5,...] [--out DIR]
//     Perplexity with the FP16 cache and with fake-quantized caches.
//
// Results are never overwritten: probe_stats.csv or NAME.csv must not exist in
// DIR (default results).
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "../shaders/common.h"
#include "allocator.h"
#include "bench_util.h"
#include "device.h"
#include "error.h"
#include "gguf.h"
#include "kv_cache.h"
#include "machine.h"
#include "qwen3.h"
#include "ref/cache_ref.h"
#include "ref/quant_ref.h"
#include "tokenizer.h"

using namespace rkv;
using namespace rkv::bench;

namespace {

typedef float f4 __attribute__((ext_vector_type(4), aligned(4)));

inline float dot128(const float* a, const float* b) {
  f4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int d = 0; d < 128; d += 16) {
    s0 += *reinterpret_cast<const f4*>(a + d) * *reinterpret_cast<const f4*>(b + d);
    s1 += *reinterpret_cast<const f4*>(a + d + 4) * *reinterpret_cast<const f4*>(b + d + 4);
    s2 += *reinterpret_cast<const f4*>(a + d + 8) * *reinterpret_cast<const f4*>(b + d + 8);
    s3 += *reinterpret_cast<const f4*>(a + d + 12) * *reinterpret_cast<const f4*>(b + d + 12);
  }
  const f4 s = (s0 + s1) + (s2 + s3);
  return (s.x + s.y) + (s.z + s.w);
}

inline void axpy128(float a, const float* x, float* y) {
  for (int d = 0; d < 128; d += 4) *reinterpret_cast<f4*>(y + d) += a * *reinterpret_cast<const f4*>(x + d);
}

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void make_dir(const std::string& d) { mkdir(d.c_str(), 0755); }

std::vector<int32_t> text_tokens(const Tokenizer& tok, const std::string& text, size_t n, const std::string& path) {
  std::vector<int32_t> ids = tok.encode(text, Specials::None);
  if (ids.size() < n)
    fatal(path + " has only " + std::to_string(ids.size()) + " tokens; " + std::to_string(n) + " needed");
  ids.resize(n);
  return ids;
}

std::vector<std::string> provenance(const GgufFile& f, const std::string& text_path, size_t tokens) {
  return {"created " + now_iso() + ", engine " + engine_id(), describe_model(f, file_id(f.path())),
          "text " + file_id(text_path).describe() + ", first " + std::to_string(tokens) + " tokens"};
}

// ---- stats ----------------------------------------------------------------------------------

// Captures the attention-ready queries of chosen positions while prefilling.
class CaptureCache : public Fp16Cache {
 public:
  CaptureCache(Device& dev, Allocator& al, const ModelDims& dims, uint32_t capacity, std::vector<uint32_t> positions)
      : Fp16Cache(dev, al, dims, capacity), positions_(std::move(positions)),
        queries_(dims.n_layer, std::vector<float>(positions_.size() * dims.n_head * RKV_D)) {}

  void encode_layer(Cmd& cmd, uint32_t layer, uint32_t pos, uint32_t n, const LayerIO& io) override {
    Fp16Cache::encode_layer(cmd, layer, pos, n, io);
    q_att_ = io.q_att;
    pos_ = pos;
    n_ = n;
    sync_ = false;
    for (uint32_t p : positions_) sync_ = sync_ || (p >= pos && p < pos + n);
  }
  bool wants_sync(uint32_t) const override { return sync_; }
  void on_sync(uint32_t layer) override {
    const float* q = static_cast<const float*>(const_cast<MTL::Buffer*>(q_att_)->contents());
    const size_t row = size_t(dims_.n_head) * RKV_D;
    for (size_t j = 0; j < positions_.size(); ++j) {
      const uint32_t p = positions_[j];
      if (p >= pos_ && p < pos_ + n_) std::memcpy(&queries_[layer][j * row], q + (p - pos_) * row, row * sizeof(float));
    }
  }
  const std::vector<float>& queries(uint32_t layer) const { return queries_[layer]; }
  const std::vector<uint32_t>& positions() const { return positions_; }

 private:
  std::vector<uint32_t> positions_;
  std::vector<std::vector<float>> queries_;  // [layer][position][head][128]
  const MTL::Buffer* q_att_ = nullptr;
  uint32_t pos_ = 0, n_ = 0;
  bool sync_ = false;
};

enum Kind { Affine = 0, Uniform = 1, Lloyd = 2 };
struct QSpec {
  const char* name;
  int bits;
  Kind kind;
};
const QSpec kSpecs[] = {{"affine3", 3, Affine}, {"uniform3", 3, Uniform}, {"lloyd3", 3, Lloyd},
                        {"affine4", 4, Affine}, {"uniform4", 4, Uniform}, {"lloyd4", 4, Lloyd},
                        {"affine8", 8, Affine}, {"uniform8", 8, Uniform}};
constexpr int kNumSpecs = sizeof(kSpecs) / sizeof(kSpecs[0]);

struct AttnCfg {
  const char* name;
  int kbits, vbits;
  Kind kind;
  bool rotate;
  bool rescue;  // L2 rescue at the default budget, plus the 32 sinks
  bool center;  // not in the spec: subtract a per-head mean (tokens 1..511) before quantizing
};
const AttnCfg kAttn[] = {{"K3/V3 norot", 3, 3, Uniform, false, false, false},
                         {"K3/V3 norot +L2", 3, 3, Uniform, false, true, false},
                         {"K3/V3 rot", 3, 3, Uniform, true, false, false},
                         {"K3/V3 rot +L2", 3, 3, Uniform, true, true, false},
                         {"K3lm/V3lm rot", 3, 3, Lloyd, true, false, false},
                         {"K4/V3 rot", 4, 3, Uniform, true, false, false},
                         {"K8/V3 rot", 8, 3, Uniform, true, false, false},
                         {"K3/V3 affine norot", 3, 3, Affine, false, false, false},
                         {"K3/V3 norot ctr", 3, 3, Uniform, false, false, true},
                         {"K3/V3 rot ctr", 3, 3, Uniform, true, false, true},
                         {"K3/V3 rot ctr +L2", 3, 3, Uniform, true, true, true}};
constexpr int kNumAttn = sizeof(kAttn) / sizeof(kAttn[0]);

// Quantizes and reconstructs one vector; returns the absolute error.
float roundtrip(const float* x, int bits, Kind kind, bool rotate, ref::Scale s, float* out) {
  float y[128], r[128];
  if (rotate) ref::rotate(x, y);
  else std::memcpy(y, x, sizeof y);
  if (kind == Affine) {
    std::memcpy(r, y, sizeof r);
    ref::affine_group(r, 128, 1, bits);
  } else {
    ref::Quantized q;
    const ref::Levels lv = kind == Lloyd ? ref::Levels::LloydMax : ref::Levels::Uniform;
    ref::quantize(y, bits, lv, s, q);
    ref::dequantize(q.codes, q.scale, bits, lv, r);
  }
  double e2 = 0;
  for (int d = 0; d < 128; ++d) e2 += double(y[d] - r[d]) * (y[d] - r[d]);
  if (out) {
    if (rotate) ref::unrotate(r, out);
    else std::memcpy(out, r, sizeof r);
  }
  return static_cast<float>(std::sqrt(e2));
}

struct StreamStats {
  double top4 = 0, top4_rot = 0, chan_top4 = 0;
  float p1 = 0, p50 = 0, p99 = 0, pmax = 0;
  double rel[kNumSpecs][2] = {}, abs_[kNumSpecs][2] = {};
};
struct AttnStats {
  double dk = 0, dv = 0, rkv = 0;
};
struct LayerResult {
  StreamStats s[2];
  AttnStats a[kNumAttn];
};

double top4_share(const float* x) {
  float t[4] = {0, 0, 0, 0};
  double xx = 0;
  for (int d = 0; d < 128; ++d) {
    const float v = x[d] * x[d];
    xx += v;
    if (v > t[3]) {
      int i = 3;
      while (i > 0 && v > t[i - 1]) { t[i] = t[i - 1]; --i; }
      t[i] = v;
    }
  }
  return xx > 0 ? (double(t[0]) + t[1] + t[2] + t[3]) / xx : 0.0;
}

StreamStats stream_stats(const std::vector<float>& X, uint32_t H, uint32_t T, ref::Scale s) {
  StreamStats st;
  const size_t n = size_t(H) * T;
  std::vector<float> norms(n);
  std::vector<double> chan(size_t(H) * 128, 0.0);
  size_t nonzero = 0;
  for (size_t i = 0; i < n; ++i) {
    const float* x = &X[i * 128];
    double xx = 0;
    for (int d = 0; d < 128; ++d) {
      xx += double(x[d]) * x[d];
      chan[(i / T) * 128 + d] += double(x[d]) * x[d];
    }
    norms[i] = static_cast<float>(std::sqrt(xx));
    float y[128];
    ref::rotate(x, y);
    st.top4 += top4_share(x);
    st.top4_rot += top4_share(y);
    if (xx > 0) ++nonzero;
    for (int q = 0; q < kNumSpecs; ++q)
      for (int r = 0; r < 2; ++r) {
        const float e = roundtrip(x, kSpecs[q].bits, kSpecs[q].kind, r == 1, s, nullptr);
        st.abs_[q][r] += e;
        if (xx > 0) st.rel[q][r] += e / std::sqrt(xx);
      }
  }
  st.top4 /= double(n);
  st.top4_rot /= double(n);
  for (int q = 0; q < kNumSpecs; ++q)
    for (int r = 0; r < 2; ++r) {
      st.abs_[q][r] /= double(n);
      st.rel[q][r] /= double(std::max<size_t>(1, nonzero));
    }
  for (uint32_t h = 0; h < H; ++h) {
    std::vector<double> c(chan.begin() + h * 128, chan.begin() + (h + 1) * 128);
    const double total = std::max(1e-30, std::accumulate(c.begin(), c.end(), 0.0));
    std::partial_sort(c.begin(), c.begin() + 4, c.end(), std::greater<double>());
    st.chan_top4 += (c[0] + c[1] + c[2] + c[3]) / total / H;
  }
  std::sort(norms.begin(), norms.end());
  auto pct = [&](double p) { return norms[std::min(n - 1, static_cast<size_t>(p * double(n - 1) + 0.5))]; };
  st.p1 = pct(0.01);
  st.p50 = pct(0.5);
  st.p99 = pct(0.99);
  st.pmax = norms.back();
  return st;
}

// Reconstructed copies of K and V for an attention config. Rescued tokens
// (the 32 sinks and the largest errors across the layer's heads) stay exact.
void reconstruct(const std::vector<float>& X, uint32_t H, uint32_t T, int bits, Kind kind, bool rotate, ref::Scale s,
                 double rescue_rate, bool center, std::vector<float>& out) {
  out.resize(X.size());
  const size_t n = size_t(H) * T;
  std::vector<float> err(n), mu(size_t(H) * 128, 0.0f);
  if (center) {  // causal: the mean of the first prefill chunk, without the first token
    const uint32_t t1 = std::min<uint32_t>(T, 512);
    for (uint32_t h = 0; h < H; ++h) {
      for (uint32_t t = 1; t < t1; ++t)
        for (int d = 0; d < 128; ++d) mu[h * 128 + d] += X[(size_t(h) * T + t) * 128 + d];
      for (int d = 0; d < 128; ++d) mu[h * 128 + d] /= float(t1 - 1);
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const float* m = &mu[(i / T) * 128];
    float x[128];
    for (int d = 0; d < 128; ++d) x[d] = X[i * 128 + d] - m[d];
    err[i] = roundtrip(x, bits, kind, rotate, s, &out[i * 128]);
    for (int d = 0; d < 128; ++d) out[i * 128 + d] += m[d];
  }
  if (rescue_rate <= 0) return;
  std::vector<std::pair<float, size_t>> cand;
  for (size_t i = 0; i < n; ++i) {
    if (i % T < RKV_SINKS) std::memcpy(&out[i * 128], &X[i * 128], 128 * sizeof(float));
    else cand.emplace_back(err[i], i);
  }
  const size_t k = std::min(cand.size(), static_cast<size_t>(std::llround(rescue_rate * double(cand.size()))));
  std::partial_sort(cand.begin(), cand.begin() + k, cand.end(), std::greater<>());
  for (size_t j = 0; j < k; ++j) std::memcpy(&out[cand[j].second * 128], &X[cand[j].second * 128], 128 * sizeof(float));
}

double rel_err(const float* a, const float* b) {
  double num = 0, den = 0;
  for (int d = 0; d < 128; ++d) {
    num += double(a[d] - b[d]) * (a[d] - b[d]);
    den += double(b[d]) * b[d];
  }
  return den > 0 ? std::sqrt(num / den) : 0.0;
}

void softmax_scores(const float* q, const float* K, uint32_t n, std::vector<float>& p) {
  p.resize(n);
  float mx = -3.0e38f;
  for (uint32_t t = 0; t < n; ++t) {
    p[t] = dot128(q, K + size_t(t) * 128);
    mx = std::max(mx, p[t]);
  }
  double s = 0;
  for (uint32_t t = 0; t < n; ++t) {
    p[t] = std::exp(p[t] - mx);
    s += p[t];
  }
  const float inv = static_cast<float>(1.0 / s);
  for (uint32_t t = 0; t < n; ++t) p[t] *= inv;
}

void weighted_sum(const std::vector<float>& p, const float* V, uint32_t n, float* o) {
  std::fill(o, o + 128, 0.0f);
  for (uint32_t t = 0; t < n; ++t) axpy128(p[t], V + size_t(t) * 128, o);
}

int run_stats(const ArgList& args) {
  const std::string model_path = args.need("model"), text_path = args.need("text");
  const size_t N = static_cast<size_t>(args.num("tokens", 8192, 512, 1l << 20));
  const uint32_t n_pos = static_cast<uint32_t>(args.num("positions", 16, 1, 512));
  const std::string out_dir = args.str("out", "results");
  args.check_used();
  make_dir(out_dir);

  Device dev;
  Allocator al(dev);
  const GgufFile f(model_path);
  Qwen3 model(dev, al, f, 512);
  const Tokenizer tok(f);
  const std::string text = read_file(text_path);
  const std::vector<int32_t> ids = text_tokens(tok, text, N, text_path);
  const Qwen3Config& c = model.cfg();
  const uint32_t H = c.n_kv, G = c.n_head / c.n_kv, L = c.n_layer, T = static_cast<uint32_t>(N);

  // Query positions: evenly spaced over the last 512 tokens, ending at the last one.
  std::vector<uint32_t> positions;
  for (uint32_t j = 0; j < n_pos; ++j) positions.push_back(T - 1 - (n_pos - 1 - j) * (512 / n_pos));
  CaptureCache cache(dev, al, c.dims(), T, positions);
  dev.commit_residency();
  const double t0 = now_s();
  model.prefill(cache, ids);
  std::fprintf(stderr, "prefilled %zu tokens in %.1f s\n", N, now_s() - t0);

  RescuePolicy pol;
  QuantProfile def;
  pol.init(def, H, T);
  const double rescue_rate = pol.rate();

  std::vector<LayerResult> res(L);
  const uint16_t* Kc = cache.keys().as<uint16_t>();
  const uint16_t* Vc = cache.values().as<uint16_t>();
  const double t1 = now_s();
  parallel_for(L, [&](size_t l) {
    const size_t layer_elems = size_t(H) * T * 128;
    std::vector<float> K(layer_elems), V(layer_elems);
    for (size_t i = 0; i < layer_elems; ++i) {
      K[i] = ref::from_half_bits(Kc[l * layer_elems + i]);
      V[i] = ref::from_half_bits(Vc[l * layer_elems + i]);
    }
    LayerResult& r = res[l];
    r.s[0] = stream_stats(K, H, T, ref::Scale::Unbiased);
    r.s[1] = stream_stats(V, H, T, ref::Scale::LeastSquares);

    // Exact attention for every captured query.
    const std::vector<float>& Q = cache.queries(static_cast<uint32_t>(l));
    const size_t nq = positions.size() * c.n_head;
    std::vector<std::vector<float>> P(nq);
    std::vector<float> O(nq * 128);
    for (size_t j = 0; j < positions.size(); ++j)
      for (uint32_t hq = 0; hq < c.n_head; ++hq) {
        const size_t i = j * c.n_head + hq;
        const uint32_t h = hq / G, n = positions[j] + 1;
        softmax_scores(&Q[i * 128], &K[size_t(h) * T * 128], n, P[i]);
        weighted_sum(P[i], &V[size_t(h) * T * 128], n, &O[i * 128]);
      }
    std::vector<float> Kq, Vq, pq, o(128);
    for (int a = 0; a < kNumAttn; ++a) {
      const AttnCfg& cfg = kAttn[a];
      reconstruct(K, H, T, cfg.kbits, cfg.kind, cfg.rotate, ref::Scale::Unbiased, cfg.rescue ? rescue_rate : 0.0, cfg.center, Kq);
      reconstruct(V, H, T, cfg.vbits, cfg.kind, cfg.rotate, ref::Scale::LeastSquares, cfg.rescue ? rescue_rate : 0.0, cfg.center, Vq);
      AttnStats& st = r.a[a];
      for (size_t j = 0; j < positions.size(); ++j)
        for (uint32_t hq = 0; hq < c.n_head; ++hq) {
          const size_t i = j * c.n_head + hq;
          const uint32_t h = hq / G, n = positions[j] + 1;
          const float* ref_o = &O[i * 128];
          softmax_scores(&Q[i * 128], &Kq[size_t(h) * T * 128], n, pq);
          weighted_sum(pq, &V[size_t(h) * T * 128], n, o.data());
          st.dk += rel_err(o.data(), ref_o);
          weighted_sum(P[i], &Vq[size_t(h) * T * 128], n, o.data());
          st.dv += rel_err(o.data(), ref_o);
          weighted_sum(pq, &Vq[size_t(h) * T * 128], n, o.data());
          st.rkv += rel_err(o.data(), ref_o);
        }
      st.dk /= double(nq);
      st.dv /= double(nq);
      st.rkv /= double(nq);
    }
    std::fprintf(stderr, "  layer %zu done\n", l);
  });
  std::fprintf(stderr, "analysis took %.1f s\n", now_s() - t1);

  // ---- CSV (long format) ----
  {
    std::vector<std::string> prov = provenance(f, text_path, N);
    prov.push_back("attention change: mean relative L2 of the attention output over " + std::to_string(positions.size()) +
                   " query positions in the last 512 tokens x " + std::to_string(c.n_head) + " query heads");
    char b[200];
    std::snprintf(b, sizeof b, "rescue in attention configs: the 32 sinks plus the largest-error %.3f%% of other tokens per layer and stream", rescue_rate * 100);
    prov.push_back(b);
    Csv csv(out_dir + "/probe_stats.csv", "", prov, "layer,stream,metric,config,value");
    const char* sn[2] = {"K", "V"};
    for (uint32_t l = 0; l < L; ++l) {
      for (int s = 0; s < 2; ++s) {
        const StreamStats& st = res[l].s[s];
        csv.row("%u,%s,top4_share,raw,%.6f", l, sn[s], st.top4);
        csv.row("%u,%s,top4_share,rotated,%.6f", l, sn[s], st.top4_rot);
        csv.row("%u,%s,top4_channel_share,raw,%.6f", l, sn[s], st.chan_top4);
        csv.row("%u,%s,norm,p1,%.6g", l, sn[s], st.p1);
        csv.row("%u,%s,norm,p50,%.6g", l, sn[s], st.p50);
        csv.row("%u,%s,norm,p99,%.6g", l, sn[s], st.p99);
        csv.row("%u,%s,norm,max,%.6g", l, sn[s], st.pmax);
        for (int q = 0; q < kNumSpecs; ++q)
          for (int r = 0; r < 2; ++r) {
            csv.row("%u,%s,rel_err,%s%s,%.6f", l, sn[s], kSpecs[q].name, r ? "+rot" : "", st.rel[q][r]);
            csv.row("%u,%s,abs_err,%s%s,%.6g", l, sn[s], kSpecs[q].name, r ? "+rot" : "", st.abs_[q][r]);
          }
      }
      for (int a = 0; a < kNumAttn; ++a) {
        csv.row("%u,K,attn_change,%s,%.6f", l, kAttn[a].name, res[l].a[a].dk);
        csv.row("%u,V,attn_change,%s,%.6f", l, kAttn[a].name, res[l].a[a].dv);
        csv.row("%u,KV,attn_change,%s,%.6f", l, kAttn[a].name, res[l].a[a].rkv);
      }
    }
  }

  // ---- Printed tables ----
  auto mean = [&](auto get) {
    double s = 0;
    for (uint32_t l = 0; l < L; ++l) s += get(res[l]);
    return s / L;
  };
  std::printf("\nPer-vector statistics of the FP16 cache, %zu-token prompt (top-4 = energy share of a vector's 4 largest\n"
              "coordinates; chan = share of the 4 largest channels in a head's total energy; norms p1/p50/p99/max)\n", N);
  std::printf("layer | K top4 raw  rot  chan | K norm p1     p50     p99     max | V top4 raw  rot  chan | V norm p1     p50     p99     max\n");
  for (uint32_t l = 0; l < L; ++l) {
    const StreamStats &k = res[l].s[0], &v = res[l].s[1];
    std::printf("%5u |       %.3f %.3f %.3f | %7.2f %7.2f %7.2f %7.2f |       %.3f %.3f %.3f | %7.3f %7.3f %7.3f %7.2f\n", l,
                k.top4, k.top4_rot, k.chan_top4, k.p1, k.p50, k.p99, k.pmax, v.top4, v.top4_rot, v.chan_top4, v.p1, v.p50,
                v.p99, v.pmax);
  }
  std::printf("\nMean relative error ||x - x^||/||x|| at 3 bits (r = with rotation), and 4/8-bit uniform with rotation\n");
  std::printf("layer | K aff3  uni3  lm3   aff3r uni3r lm3r  uni4r uni8r | V aff3  uni3  lm3   aff3r uni3r lm3r  uni4r uni8r\n");
  for (uint32_t l = 0; l < L; ++l) {
    std::printf("%5u |", l);
    for (int s = 0; s < 2; ++s) {
      const StreamStats& st = res[l].s[s];
      std::printf("   %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.4f %s", st.rel[0][0], st.rel[1][0], st.rel[2][0], st.rel[0][1],
                  st.rel[1][1], st.rel[2][1], st.rel[4][1], st.rel[7][1], s == 0 ? "|" : "");
    }
    std::printf("\n");
  }
  std::printf("mean  |");
  for (int s = 0; s < 2; ++s) {
    const int idx[8][2] = {{0, 0}, {1, 0}, {2, 0}, {0, 1}, {1, 1}, {2, 1}, {4, 1}, {7, 1}};
    std::printf("  ");
    for (auto& ix : idx) std::printf(" %.3f", mean([&](const LayerResult& r) { return r.s[s].rel[ix[0]][ix[1]]; }));
    std::printf(" %s", s == 0 ? "|" : "");
  }
  std::printf("\n\nMean change in attention output ||o^ - o||/||o|| (K only / V only / both)\n");
  std::printf("layer");
  for (int a = 0; a < kNumAttn; ++a) std::printf(" | %-20s", kAttn[a].name);
  std::printf("\n");
  for (uint32_t l = 0; l <= L; ++l) {
    if (l == L) std::printf(" mean");
    else std::printf("%5u", l);
    for (int a = 0; a < kNumAttn; ++a) {
      const double dk = l == L ? mean([&](const LayerResult& r) { return r.a[a].dk; }) : res[l].a[a].dk;
      const double dv = l == L ? mean([&](const LayerResult& r) { return r.a[a].dv; }) : res[l].a[a].dv;
      const double rkv = l == L ? mean([&](const LayerResult& r) { return r.a[a].rkv; }) : res[l].a[a].rkv;
      std::printf(" | %.3f %.3f %.3f     ", dk, dv, rkv);
    }
    std::printf("\n");
  }
  std::printf("\nwrote %s/probe_stats.csv\n", out_dir.c_str());
  return 0;
}

// ---- ppl ------------------------------------------------------------------------------------

struct PplRun {
  std::vector<double> nll;
  std::vector<int32_t> argmax;
  double wall_s = 0, gpu_s = 0;
};

PplRun run_text(Qwen3& model, KvCache& cache, const std::vector<int32_t>& ids, uint32_t chunk, const std::string& label) {
  const size_t N = ids.size();
  const uint32_t V = model.cfg().n_vocab;
  PplRun r;
  r.nll.assign(N - 1, 0.0);
  r.argmax.assign(N - 1, -1);
  std::vector<int32_t> targets(N);
  for (size_t i = 0; i < N; ++i) targets[i] = i + 1 < N ? ids[i + 1] : -1;
  std::vector<RowScore> sc(chunk);
  cache.reset();
  const double t0 = now_s();
  double sum = 0;
  size_t next_report = 4096;
  for (size_t i = 0; i < N; i += chunk) {
    const uint32_t n = static_cast<uint32_t>(std::min<size_t>(chunk, N - i));
    model.forward(cache, ids.data() + i, n, n);
    r.gpu_s += model.gpu_ms() / 1000.0;
    score_rows(model.logits(), n, V, targets.data() + i, sc.data());
    for (uint32_t k = 0; k < n; ++k)
      if (i + k < N - 1) {
        r.nll[i + k] = sc[k].nll;
        r.argmax[i + k] = sc[k].argmax;
        sum += sc[k].nll;
      }
    if (i + n >= next_report || i + n == N) {
      const size_t done = std::min(i + n, N - 1);
      std::fprintf(stderr, "  [%s] %zu/%zu tokens, ppl so far %.4f, %.0f s\n", label.c_str(), i + n, N,
                   std::exp(sum / double(done)), now_s() - t0);
      next_report += 4096;
    }
  }
  r.wall_s = now_s() - t0;
  return r;
}

// The FP16 baseline of one (model, text, tokens, chunk) is cached on disk so
// that later profile runs can be paired with it without recomputing it.
bool load_baseline(const std::string& path, const std::string& key, PplRun& r) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  char k[256] = {};
  size_t n = 0;
  bool ok = std::fread(k, 1, sizeof k, f) == sizeof k && key == k && std::fread(&n, sizeof n, 1, f) == 1;
  if (ok) {
    r.nll.resize(n);
    r.argmax.resize(n);
    ok = std::fread(r.nll.data(), sizeof(double), n, f) == n && std::fread(r.argmax.data(), sizeof(int32_t), n, f) == n &&
         std::fread(&r.wall_s, sizeof(double), 1, f) == 1 && std::fread(&r.gpu_s, sizeof(double), 1, f) == 1;
  }
  std::fclose(f);
  return ok;
}

void save_baseline(const std::string& path, const std::string& key, const PplRun& r) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) fatal("cannot write " + path);
  char k[256] = {};
  std::snprintf(k, sizeof k, "%s", key.c_str());
  const size_t n = r.nll.size();
  std::fwrite(k, 1, sizeof k, f);
  std::fwrite(&n, sizeof n, 1, f);
  std::fwrite(r.nll.data(), sizeof(double), n, f);
  std::fwrite(r.argmax.data(), sizeof(int32_t), n, f);
  std::fwrite(&r.wall_s, sizeof(double), 1, f);
  std::fwrite(&r.gpu_s, sizeof(double), 1, f);
  std::fclose(f);
}

int run_ppl(const ArgList& args) {
  const std::string model_path = args.need("model"), text_path = args.need("text");
  const size_t N = static_cast<size_t>(args.num("tokens", 32768, 2, 1l << 20));
  const uint32_t chunk = static_cast<uint32_t>(args.num("chunk", 32, 1, 4096));
  const std::string list =
      args.str("profiles", "fp16,k3-v3-norot-l2-2.5,k3-v3-rot-l2-2.5,k4-v3-rot-l2-2.5,k8-v3-rot-l2-2.5");
  const std::string out_dir = args.str("out", "results");
  const std::string out_name = args.need("name");
  const bool fresh = args.flag("fresh-baseline");
  args.check_used();
  make_dir(out_dir);

  std::vector<std::string> specs = split_list(list);
  if (specs.empty() || specs[0] != "fp16") specs.insert(specs.begin(), "fp16");
  check_profiles(specs);

  Device dev;
  Allocator al(dev);
  const GgufFile f(model_path);
  Qwen3 model(dev, al, f, chunk);
  const Tokenizer tok(f);
  const std::string text = read_file(text_path);
  const std::vector<int32_t> ids = text_tokens(tok, text, N, text_path);
  const ModelDims dims = model.cfg().dims();

  std::vector<std::string> prov = provenance(f, text_path, N);
  prov.push_back("one context of " + std::to_string(N) + " tokens, prefilled in chunks of " + std::to_string(chunk) +
                 "; every token after the first is scored");
  prov.push_back("fake quantization: sealed blocks are quantized and reconstructed inside the FP16 cache; the newest 32-63 tokens stay exact");
  Csv csv(out_dir + "/" + out_name + ".csv", "", prov,
          "profile,tokens_scored,ppl,delta_ppl_pct,top1_agree_pct,mean_abs_dnll,k_rescued_pct,v_rescued_pct,k_overflow,v_overflow,wall_s,gpu_s");
  const size_t bucket = 4096;
  Csv bcsv(out_dir + "/" + out_name + "_by_position.csv", "", prov, "profile,first_token,last_token,ppl");

  PplRun base;
  double base_ppl = 0;
  const std::string base_key = file_id(f.path()).sha256 + "|" + sha256_hex(text) + "|" + engine_id() + "|" + std::to_string(N) +
                               "|" + std::to_string(chunk);
  const std::string base_path = out_dir + "/.fp16_baseline_" + sha256_hex(base_key).substr(0, 16) + ".bin";
  std::printf("\n%-28s %9s %8s %8s %9s %8s %8s %9s %7s\n", "profile", "ppl", "dppl%", "top1%", "|dnll|", "K resc%", "V resc%",
              "overflow", "min");
  for (const std::string& spec : specs) {
    QuantProfile p;
    const bool quant = parse_profile(spec, p);
    const std::string label = quant ? p.name() : "fp16";
    PplRun r;
    std::unique_ptr<KvCache> cache;
    if (!quant && !fresh && load_baseline(base_path, base_key, r)) {
      std::fprintf(stderr, "  [fp16] loaded the cached baseline %s\n", base_name(base_path).c_str());
    } else {
      if (quant) cache = std::make_unique<FakeQuantCache>(dev, al, dims, static_cast<uint32_t>(N), p, model.key_facts(p));
      else cache = std::make_unique<Fp16Cache>(dev, al, dims, static_cast<uint32_t>(N));
      dev.commit_residency();
      r = run_text(model, *cache, ids, chunk, label);
      if (!quant) save_baseline(base_path, base_key, r);
    }
    double sum = 0;
    for (double x : r.nll) sum += x;
    const double ppl = std::exp(sum / double(r.nll.size()));
    double agree = 100.0, dnll = 0.0;
    if (!quant) {
      base = r;
      base_ppl = ppl;
    } else {
      size_t same = 0;
      for (size_t i = 0; i < r.nll.size(); ++i) {
        same += r.argmax[i] == base.argmax[i];
        dnll += std::fabs(r.nll[i] - base.nll[i]);
      }
      agree = 100.0 * double(same) / double(r.nll.size());
      dnll /= double(r.nll.size());
    }
    double kres = 0, vres = 0;
    uint64_t kov = 0, vov = 0;
    if (quant) {
      const auto* fq = static_cast<FakeQuantCache*>(cache.get());
      const auto tk = fq->totals(0), tv = fq->totals(1);
      if (tk.nonfinite + tv.nonfinite > 0) fatal(label + ": the cache holds a NaN or an infinity");
      kres = tk.sealed ? 100.0 * double(tk.rescued) / double(tk.sealed) : 0.0;
      vres = tv.sealed ? 100.0 * double(tv.rescued) / double(tv.sealed) : 0.0;
      kov = tk.overflow;
      vov = tv.overflow;
    }
    const double dppl = 100.0 * (ppl / base_ppl - 1.0);
    std::printf("%-28s %9.4f %+8.3f %8.2f %9.5f %8.3f %8.3f %9llu %7.1f\n", label.c_str(), ppl, dppl, agree, dnll, kres, vres,
                static_cast<unsigned long long>(kov + vov), r.wall_s / 60.0);
    std::fflush(stdout);
    csv.row("%s,%zu,%.6f,%.4f,%.4f,%.6f,%.4f,%.4f,%llu,%llu,%.1f,%.1f", label.c_str(), r.nll.size(), ppl, dppl, agree, dnll,
            kres, vres, static_cast<unsigned long long>(kov), static_cast<unsigned long long>(vov), r.wall_s, r.gpu_s);
    for (size_t b0 = 0; b0 < r.nll.size(); b0 += bucket) {
      const size_t b1 = std::min(r.nll.size(), b0 + bucket);
      double s = 0;
      for (size_t i = b0; i < b1; ++i) s += r.nll[i];
      bcsv.row("%s,%zu,%zu,%.6f", label.c_str(), b0 + 1, b1, std::exp(s / double(b1 - b0)));
    }
  }
  std::printf("\nwrote %s/%s.csv\n", out_dir.c_str(), out_name.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  return run_main([&] {
    const std::string mode = argc < 2 ? "" : argv[1];
    int (*const run)(const ArgList&) = mode == "stats" ? run_stats : mode == "ppl" ? run_ppl : nullptr;
    if (!run) {
      std::fprintf(stderr,
                   "usage: rescuekv_probe stats --model GGUF --text FILE [--tokens 8192] [--positions 16] [--out DIR]\n"
                   "       rescuekv_probe ppl --model GGUF --text FILE --name NAME [--tokens 32768] [--chunk 32] [--profiles LIST] [--out DIR]\n");
      return 2;
    }
    const ArgList args(argc, argv, 2);
    const KeepAwake awake("rescuekv_probe " + mode, false);
    return run(args);
  });
}
