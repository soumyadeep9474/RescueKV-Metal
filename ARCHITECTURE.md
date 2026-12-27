# Architecture

RescueKV-Metal is one C++20 program that drives Metal compute kernels
through the metal-cpp headers. This document describes the KV cache format,
the rescue policy, the kernels, the host runtime and the Qwen3 runner.
Measured numbers are in [RESULTS.md](RESULTS.md). The reasons behind the
main choices are in [DECISIONS.md](DECISIONS.md).

## Contents

- [The idea in one picture](#the-idea-in-one-picture)
- [Cache format](#cache-format)
- [Rescue policy](#rescue-policy)
- [Attention kernels](#attention-kernels)
- [Qwen3 runner](#qwen3-runner)
- [Host runtime](#host-runtime)
- [Source map](#source-map)
- [How correctness is checked](#how-correctness-is-checked)

## The idea in one picture

```
new K, V ─► append: rotate ─► FP16 hot window (32–63 newest tokens)
                                   │ every 32 tokens
                                   ▼
            seal: quantize ─► reconstruct in registers ─► error ‖x − x̂‖₂ per token
                  ├─ 3-bit codes + one FP16 scale per vector
                  └─ error > τ (or one of the first 32 tokens): copy the row to the pool (INT8 or FP16)
                                   │
attention ◄── 3-bit blocks + pool rows + hot window, one online softmax
```

Most Keys and Values live in 3 bits. A few tokens would lose too much in
3 bits, and those are the ones whose reconstruction error is largest. The
seal kernel measures that error for every vector while the vector is still
in registers, and rescues the worst ones into a pool of full-precision rows.
Attention never needs to know which tokens were rescued in advance: a
per-block bitmask tells it where each token lives.

## Cache format

The cache is allocated once, for the capacity given with `--ctx`. Each layer
has two streams, K and V. Each stream has 8 KV heads of 128 dimensions in
Qwen3-4B.

### Rotation

Every stored vector, and every query, is multiplied by a sign-randomized
Hadamard matrix, `y = H·D·x/√128`. The rotation spreads outlier coordinates
over all 128 dimensions, so one set of fixed 3-bit levels fits every
coordinate (the TurboQuant observation). Attention runs entirely in the
rotated space; the merge step rotates the output back once.

### Quantizer

- Codes are uniform. Each coordinate is divided by `0.5865 σ`, where σ is
  the vector's RMS and 0.5865 is the optimal uniform step for a Gaussian.
  The result is rounded down and offset into 0–7. Code k stands for the
  level `k − 3.5`.
- Each vector stores one FP16 scale `s`. The reconstruction is `x̂ = s · c`,
  where c holds the levels:
  - Keys use `s = ‖x‖² / (x·c)`. This keeps `q·k` unbiased.
  - Values use the least-squares scale `s = (x·c) / (c·c)`.
- The reconstruction error `‖x − s·c‖₂` is computed with the scale already
  rounded to FP16, so it matches what attention will read.
- 4-bit and 8-bit widths, and Lloyd-Max levels, exist for the ablations.
  The bit widths of K and V are independent function constants.

### Key centering

Qwen3's Keys share a large per-head component: about 46% of a head's energy
sits in 4 fixed channels. A per-vector scale spends its few levels on that
shared part. So, before quantizing, each Key has a per-head mean μ
subtracted:

- μ is the mean of the rotated Keys present at the first seal of each layer
  (positions 1 to 511 at most; position 0 is left out). It is fixed from
  then on.
- A quantized Key is `μ + s·c`, so its score is `q·μ + s·(q·c)`. Decode
  computes `q·μ` once per head and adds it to the score of every quantized
  Key. The prefill tile loader adds μ to each dequantized Key.
- Pool rows and hot-window rows are stored uncentered and scored as they
  are. Values are not centered.

Centering is what makes 3-bit Keys work on this model. With rotation and
L2 rescue into a 2.5% FP16 pool, perplexity is 21.4% above FP16 without
it and 0.34% above with it. It is an addition to the original design; see
[DECISIONS.md](DECISIONS.md#d2-profile-k3v3-with-key-centering).

### Memory layout

For each layer, stream (K or V) and KV head:

| Part | Size | Content |
|---|---|---|
| codes | 48 bytes per vector | 128 × 3-bit codes, packed |
| scales | 2 bytes per vector | one FP16 scale |
| directory | 8 bytes per 32-token block | `{mask, base}`: bit *i* of the mask marks token *i* as rescued; its pool slot is `base + popcount(mask & (bit − 1))` |
| pool | ρ × sealable capacity × 8 heads rows per layer and stream, shared by its heads (13,095 rows at 32K and 5%, the default) | INT8 rows (128 bytes plus one FP16 scale), the default, or FP16 rows (256 bytes) with `--pool fp16` |
| hot window | 64 FP16 rows per head | ring of the newest tokens, for decode |
| prefill scratch | `max_chunk + 64` rows per KV head | shared by all layers during prefill |

Size per stored element, from the design:

```
b + 16/128 + 64/(32·128) + 16ρ   bits   (codes, scale, directory, FP16 pool at rescue rate ρ)
b + 16/128 + 64/(32·128) + ρ(8 + 16/128)   bits with the INT8 pool
```

For K3/V3 with the default 5% INT8 pool this is 3.55 bits, 4.51× smaller
than FP16 (16 bits). With a 2.5% FP16 pool it is 3.54 bits, 4.52×. The
allocated size at 32K is 4.47× smaller than FP16 for both. The gap is the
fixed hot window, the scratch and the alignment.

### When tokens are sealed

A token stays in the FP16 hot window until a whole block of 32 newer tokens
exists behind it: after `len` tokens, the sealed prefix is
`len ≥ 64 ? (len − 32) / 32 · 32 : 0`. So the newest 32–63 tokens are always
exact. Tokens sealed before are never re-sealed or moved.

## Rescue policy

- **Trigger.** The L2 trigger rescues a token when `‖x − x̂‖₂ > τ`. This
  absolute error bounds the score error: `|Δscore| ≤ ‖q‖ · ‖x − x̂‖₂ / √128`.
- **Threshold.** τ is set per layer and per stream from a log-spaced
  histogram of the errors of every token sealed so far. The histogram is
  accumulated on the GPU. τ is paced so that what remains of 90% of the pool
  spreads evenly over the capacity that is still unsealed.
- **First seal.** The first seal of each layer runs a statistics-only pass
  first: it fills the histogram and writes nothing else. The CPU then sets
  the first τ, and the real seal runs. The model supports this with a
  mid-forward sync (see [the cache interface](#the-cache-interface)).
- **Sinks.** The first 32 tokens are always rescued (attention sinks). They
  count toward the budget.
- **Other triggers, for the ablations.** Small Key norm (the OTT rule; it
  skips layers 0 and 1), random, and none.
- **Overflow.** One atomic add per block claims all of the block's pool
  rows. A claim past the end of the pool keeps the 3-bit version and
  increments an overflow counter. Nothing is ever written out of bounds.

## Attention kernels

All kernels are in `shaders/`. They follow three rules:

- Scores, sums and outputs are accumulated in float.
- Running maxima start at `-FLT_MAX`. Masked scores are `-INFINITY`, so a
  row that sees no key contributes exactly zero rather than NaN.
- Every thread reaches every threadgroup barrier.

### Append and seal (`rescuekv_append.metal`)

- `rkv_append` rotates Q, K and V and writes K and V to the hot ring
  (decode) or to the prefill scratch.
- `rkv_seal` runs one threadgroup per 32-token block, KV head and stream.
  Its 8 simdgroups each hold 4 tokens in registers (a function constant
  allows 32 simdgroups of 1 token). Each vector is loaded once: the Key is
  centered, quantized, reconstructed, and its error measured. The codes and
  the scale are written, the error goes into the histogram, and the rescue
  decision goes to threadgroup memory. After a barrier, one thread builds
  the block mask and claims all the block's pool rows with a single atomic
  add, then writes `{mask, base}` to the directory. After a second barrier,
  each simdgroup copies its rescued vectors from registers to their slots.
- `rkv_mean` computes the Key mean μ for centering. `rkv_copy_rows` moves
  rows between the hot ring and the prefill scratch.

### Decode (`rescuekv_attn.metal`)

Decode follows the Flash-Decoding structure:

1. The map kernel splits the sealed prefix into partitions aligned to
   32-token blocks (64 by default) and emits one partial per partition and
   query head: running maximum, denominator and output vector. One
   simdgroup handles one partition of one KV head, and scores all 4 query
   heads that share that KV head, so each stored vector is unpacked once,
   as MLX's `sdpa_vector` does. The hot window is the last partial.
2. `rkv_attn_merge` takes the global maximum, rescales and sums the
   partials, divides, and rotates the result back.

There are two map kernels. `rkv_attn_map` works a block of 32 tokens at a
time and serves 1, 2 or 4 query heads per KV head (Qwen3-4B has 4).
`rkv_attn_map_tok`, the phase 6 kernel, works one token at a time and
serves 8. Benchmarks can force it with a profile ending in `@tok`
([D15](DECISIONS.md#d15-decode-attention-a-block-at-a-time)).

The per-token kernel computes every score with a 32-lane sum per query head,
and every lane redoes the online softmax, which rescales its share of the
output for each token. The block kernel removes most of that work. On the
M5, moving values between lanes costs far more than arithmetic, so the
design keeps such moves few:

- **Keys.** A block is taken in chunks of 8 tokens (32 / G for G query
  heads per KV head). Each lane dots its 4 elements with all 8 tokens for
  the 4 heads, which gives 32 partial sums. Halving steps across lanes
  then leave lane L with the full score of one token and one head (token
  L / 4, head L mod 4). Each lane takes the chunk's tokens in an order
  XORed with its own index, which lines up the partners of each step, so
  no selects are needed. That is about one shuffle per partial sum,
  against five for a separate sum per score.
- **Softmax.** One maximum per head for the whole block, so the output is
  rescaled once per block instead of once per token.
- **Values.** The weights go through threadgroup memory: one load gives a
  token's weights for all 4 heads, and each lane accumulates its 4
  elements.
- **Codes.** Codes are not turned into levels. A lane masks its codes in
  place and converts them, which gives code × 2^position; the query is
  scaled by 2^−position beforehand, so the dot is Σ q·code. The level
  offset (2^b − 1)/2 is subtracted once per score (offset × Σq) and once
  per block for the Values (offset times the block's weights). The Value
  scale goes into the weight. Lloyd-Max levels are looked up as before.
- **Rescued vectors.** The seal writes codes and scales for every token,
  so the loops read every token from the codes. A rescued Key's score is
  then replaced by the score of its pool row; a rescued Value's weight is
  left out of the loop and applied to its pool row afterwards.

On the M5, both kernels are limited by GPU work, not by memory. Timed
alone at 32K, the block kernel reads its cache at about 61 GB/s, against
32 GB/s for the per-token kernel and 121 GB/s for the FP16 kernel. It is
2.28× faster than the FP16 kernel in one layer and 1.76× over all 36
layers. Inside the model, it makes a 32K decode step 1.33× faster than
with the FP16 cache, against 0.97× for the per-token kernel
([decode a block at a time](RESULTS.md#after-phase-8-decode-a-block-at-a-time)).

### Prefill (`rescuekv_attn.metal`, `mpp_attn.h`)

The prompt is processed in chunks: up to 512 tokens in the command-line
program, 32 in the perplexity runs. For each layer:

1. The unsealed rows of the hot ring are copied to the prefill scratch, and
   `rkv_append` writes the chunk's K and V after them.
2. Attention covers the sealed prefix, then the scratch rows (hot window and
   chunk) under a causal mask.
3. Every block that is now complete is sealed straight from the scratch.
   The newest 32–63 tokens stay unsealed and go back to the hot ring.

The next layer then reuses the scratch.

`rkv_attn_prefill` runs on the GPU's matrix units through Metal 4 tensor
operations (`MetalPerformancePrimitives`, a header-only shader library):

- A simdgroup owns 16 query rows (16 / G positions × the G query heads of
  one KV head), and a threadgroup has 4 simdgroups.
- For each tile of 64 keys it computes `S = Q·Kᵀ` on the matrix units, runs
  an online softmax, and accumulates `O += P·V`.
- A tile loader dequantizes sealed blocks, or copies pool and hot rows, into
  threadgroup memory.
- Long prefixes are split into key partitions, which `prefill_merge`
  combines.
- The dequantizing tile loader is the main cost over FP16. Inside the
  model, RescueKV's prefill attention takes 16–21% longer than FP16's.
- The fast softmax path depends on the layout of the cooperative tensor
  fragments. A probe kernel (`prefill_layout_probe`) measures that layout on
  the GPU at startup. If it differs from the expected one, a generic path
  that asks the tensor for each element's coordinates is used instead.

### FP16 baseline (`fp16_attn.metal`)

The FP16 cache uses the same map, merge and prefill structure, the same head
sharing and the same tuning, with plain FP16 K and V and no rotation. Speed
comparisons are therefore like for like.

### Model kernels (`model.metal`)

The model kernels are:

- embedding lookup (`embed`) and RMSNorm (`rmsnorm`);
- Q/K RMSNorm with NEOX-style RoPE (`qk_norm_rope`);
- SwiGLU (`swiglu`);
- the matrix products: `matvec_q4k` and `matvec_q6k` for decode (one
  token), and `gemm_tensor` for prefill (matrix units, 32 or 64 tokens per
  threadgroup).

The output and down projections add their result into the residual stream
directly.

## Qwen3 runner

### Model file

`gguf.cpp` parses GGUF v3 and maps the file read-only (`mmap`). Metal
buffers wrap the page-aligned mapping without copying. When the file is
larger than `maxBufferLength`, it is covered by overlapping views, each
large enough to hold any tensor whole.

Every shape and constant comes from the file: layer count, head counts, head
size, RoPE base, context length and the RMS epsilon. Supported tensor types
are F32, F16, Q4_K and Q6_K; any other type stops the program and names the
tensor. When the file has no `output.weight`, the token embedding is reused.

### Tokenizer and sampler

`tokenizer.cpp` builds Qwen3's byte-level BPE from the vocabulary and merges
stored in the GGUF, with its own Unicode tables (`unicode_data.h`, generated
by `scripts/gen_unicode.swift`). The CLI wraps the prompt in the chat
template unless `--raw` is given. `sampler.cpp` does greedy decoding by
default, and temperature, top-k and top-p when asked.

### Forward pass

For each chunk of tokens (`qwen3.cpp`):

```
embed
for each of the 36 layers:
    RMSNorm → Q, K, V projections (matvec for one token, GEMM for a chunk)
    RMSNorm on Q and K per head → RoPE
    cache.encode_layer: append, attention, seal
    (if the cache asks for a sync: run, cache.on_sync, cache.encode_resume)
    output projection + residual → RMSNorm → SwiGLU feed-forward + residual
final RMSNorm on the rows that need logits → logits
cache.end_forward
```

The whole chunk is one command buffer, except where the cache asks for a
sync.

### The cache interface

The FP16 cache and the RescueKV cache implement one interface (`KvCache` in
`src/kv_cache.h`), so the model does not know which one it drives:

| Method | Purpose |
|---|---|
| `begin_forward(pos, n)` | a chunk of n tokens at positions `[pos, pos + n)` is about to be encoded |
| `encode_layer(cmd, layer, pos, n, io)` | append the layer's K and V and write the attention output |
| `wants_sync(layer)`, `on_sync(layer)`, `encode_resume(cmd, layer)` | split the forward when the CPU must read GPU results (the first τ) |
| `end_forward(pos, n)` | the chunk's last command buffer has completed |
| `allocated_bytes()`, `used_bytes()` | allocated size of every cache buffer, and bytes holding tokens now |
| `save()`, `restore(state)` | snapshot of the hot window and counters, to ask several questions after one document; never rewinds past a sealed block |
| `reset()` | empty the cache |

## Host runtime

`device.cpp` and `allocator.cpp` wrap metal-cpp:

- metal-cpp has no automatic reference counting. Objects are held in
  `NS::SharedPtr`, and each command-buffer scope has its own
  `NS::AutoreleasePool`.
- One `MTL::CommandQueue`, and one serial compute encoder per command
  buffer, so every dispatch sees the previous one's writes.
- Every buffer uses `MTL::ResourceStorageModeShared`. The CPU reads shared
  buffers only after their command buffer completes.
- Weights and cache sit in an `MTL::ResidencySet`, so macOS keeps them
  resident.
- Pipelines are cached by kernel name and function constants. The constants
  (`RKV_FC_*` in `shaders/common.h`) select bit widths, rotation, Lloyd-Max
  levels, the rescue trigger, the pool format and the group size, so each
  configuration gets a specialized kernel.
- GPU time is taken from `GPUStartTime` and `GPUEndTime` of each command
  buffer, not from wall clock.
- The allocator counts the allocated bytes of every buffer by category and
  refuses a buffer larger than `maxBufferLength`. The command-line program
  refuses a `--ctx` whose weights, cache and activations together exceed
  the GPU's `recommendedMaxWorkingSetSize`.
- Two diagnostics: `RESCUEKV_GPU_TIMEOUT=<s>` exits with code 75 when a
  command buffer does not finish in time, and `RESCUEKV_GPU_TRACE=1` gives
  each dispatch its own encoder, so that report names the unfinished kernel.

Shaders are compiled at build time with `xcrun metal -fno-fast-math` into
`build/rescuekv.metallib`, using the newest Metal shading language standard
that compiles; `fast::exp` is called explicitly where it is wanted.

## Source map

| Path | Role |
|---|---|
| `src/main.cpp` | the `rescuekv` command-line program |
| `src/device.*`, `src/allocator.*` | Metal device, command buffers, pipelines, buffers |
| `src/gguf.*` | GGUF parsing and zero-copy weight buffers |
| `src/tokenizer.*`, `src/unicode_data.h`, `src/sampler.*` | tokenizer and sampling |
| `src/qwen3.*` | Qwen3 configuration and forward pass |
| `src/kv_cache.*` | the FP16 cache, the RescueKV cache, profiles and rescue policy |
| `src/ref/` | plain C++ reference: quantizer, cache and model |
| `shaders/common.h` | definitions shared by host and shaders: layouts, argument structs, function constants |
| `shaders/rescuekv_append.metal` | append and seal |
| `shaders/rescuekv_attn.metal`, `shaders/mpp_attn.h` | RescueKV attention: decode and prefill |
| `shaders/fp16_attn.metal` | FP16 baseline attention |
| `shaders/model.metal` | model kernels |
| `shaders/fakequant.metal` | fake quantization inside the FP16 cache, for the probe |
| `tests/` | test runner and tests |
| `bench/probe.cpp` | `rescuekv_probe`: quantizer statistics and fake-quantized perplexity (phase 4) |
| `bench/eval.cpp` | `rescuekv_eval`: perplexity, top-1 agreement and KL against FP16; long-context tasks |
| `bench/kernels.cpp`, `bench/synth.h` | `rescuekv_kernels`: kernel and whole-step timings, cache sizes |
| `scripts/` | preflight check, one-command reproduction, Ollama reference, table generator |

## How correctness is checked

Every GPU kernel is compared against the plain C++ reference in `src/ref/`.
`rescuekv_tests` has these groups (run one with
`./build/rescuekv_tests <group>`, list them with `--list`):

| Group | What it checks |
|---|---|
| `ref` | pack/unpack round trip, rotation round trip, Gaussian quantizer error, seal and lookup, overflow, threshold quantiles, attention invariance under rotation |
| `metal` | device information; FP16 attention kernels against the reference |
| `model` | GGUF loading, matrix kernels, norm/RoPE/attention kernels, whole forward pass against the CPU model |
| `ollama` | tokenizer token counts and the first greedy token against a running Ollama (tests only, never at run time) |
| `probe` | fake quantization against the reference, overflow counting, rescue calibration |
| `seal` | append, seal codes and rescue decisions against the reference, overflow bounds, a statistics-only pass that writes nothing else, determinism over 50 runs, seal time |
| `attn` | decode and prefill attention against the reference, long contexts, partials, 1, 2, 4 and 8 query heads per KV head with both decode kernels, snapshot restore, 100% rescue against the FP16 kernel |

The tests need the model: set `RESCUEKV_GGUF=<file.gguf>`, or
`RESCUEKV_TAG=<ollama tag>` to read the file behind an Ollama tag (default
`qwen3:4b-instruct-2507-q4_K_M`). The `ollama` group needs Ollama running on
port 11434, or the port in `RESCUEKV_OLLAMA_PORT`.
