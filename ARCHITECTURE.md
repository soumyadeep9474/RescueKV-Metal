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
  where c holds the levels. There are two scales:
  - unbiased, `s = ‖x‖² / (x·c)`: x̂ has the full length of x along x, so
    `q·k` is not shrunk. Keys use it.
  - least squares, `s = (x·c) / (c·c)`: the smallest error, but x̂ is shorter
    than x by the share of its squared error, 4% with 3 bits and 12% with 2.
    Values use it, unless the profile has `unbv`: with 2-bit Values the
    unbiased scale does half the damage.
- The reconstruction error `‖x − s·c‖₂` is computed with the scale already
  rounded to FP16, so it matches what attention will read.
- 2-bit, 4-bit and 8-bit widths, and Lloyd-Max levels, exist for the
  ablations. The bit widths of K and V are independent function constants.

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
| codes | 48 bytes per vector | 128 × 3-bit codes, packed (below) |
| scales | 2 bytes per vector | one FP16 scale: that of the codes, or that of the token's INT8 pool row if it has one |
| directory | 8 bytes per 32-token block | `{mask, base}`: bit *i* of the mask marks token *i* as rescued; its pool slot is `base + popcount(mask & (bit − 1))` |
| pool | ρ × sealable capacity × 8 heads rows per layer and stream, shared by its heads (13,095 rows at 32K and 5%, the default) | INT8 rows (128 bytes plus one FP16 scale), the default, or FP16 rows (256 bytes) with `--pool fp16` |
| hot window | 64 FP16 rows per head | ring of the newest tokens, for decode |
| prefill scratch | `max_chunk + 64` rows per KV head | shared by all layers during prefill |

**How codes are packed.** A row is four quarters of 32 codes, so that a
quarter of 3-bit codes is three 32-bit words. The words are laid out for
whole-word unpacking: `w & 0x07070707` and `(w >> 3) & 0x07070707` give the
first 24 codes as bytes in their order, and the leftover bits of the words
hold the last 8. No code is moved by itself. 4-bit codes take a low and a
high half of each byte in the same way.

**Scales of rescued tokens.** The seal writes codes for every token. When a
token gets an INT8 pool row, the row's scale takes the place of the codes'
scale in the scale array, and the codes' scale moves to the pool. So decode
finds the scale of every token in one array, rescued or not, and the codes
could still be used again if the row were given up.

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
exact. Tokens sealed before are never re-sealed or moved, unless the cache is
cut in the middle of their block ([going back](#going-back)).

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
- **Overflow.** A seal hands out the pool's last rows by error: when more
  vectors want a row than are left, the largest errors get one, and among
  equal errors the first in (head, position) order. The others keep their
  3-bit version and are counted. The result depends on the data alone, not on
  which thread ran first, and nothing is ever written out of bounds.
- **NaN and infinity.** A vector that holds one always goes to the pool, gets
  a NaN scale, and is counted. If no row is left, it reads back as NaN, so it
  can never pass for a good vector. The Key mean leaves such vectors out.

## Attention kernels

All kernels are in `shaders/`. They follow three rules:

- Scores, sums and outputs are accumulated in float.
- Running maxima start at `-FLT_MAX`. Masked scores are `-INFINITY`, so a
  row that sees no key contributes exactly zero rather than NaN.
- Every thread reaches every threadgroup barrier.

### Append and seal (`rescuekv_append.metal`)

- `rkv_append` rotates Q, K and V and writes K and V to the hot ring
  (decode) or to the prefill scratch. For the integer decode kernel it also
  writes the query as int8 (below).
- A seal takes three passes, each its own dispatch:
  1. `rkv_seal` runs one simdgroup per token, KV head and stream. The Key is
     centered, quantized, reconstructed in registers, and its error measured.
     The codes and the scale are written, the error goes into the histogram,
     and a 16-bit *rescue key* is stored: 0 if the vector does not trip the
     trigger, else its error in half precision, whose bits sort like the
     error. Sinks and vectors with a NaN or an infinity have the highest key.
  2. `rkv_assign` runs one threadgroup per stream. It counts the keys. If they
     do not all fit in the rows left, it finds the key at which the pool runs
     out with a 256-bin histogram of the high byte and one of the low byte.
     It then writes `{mask, base}` for every block and the counters. Rows are
     numbered in (head, position) order.
  3. `rkv_rescue` copies the rescued vectors to their rows. An INT8 row and
     the token's codes swap scales.
- `rkv_mean` computes the Key mean μ for centering. `rkv_copy_rows` moves
  rows between the hot ring and the prefill scratch.

### Decode (`rescuekv_decode.metal`)

Decode follows the Flash-Decoding structure, in three kernels:

1. `rkv_attn_int8` splits the sealed prefix into partitions of whole
   32-token blocks and emits one partial per partition and query head:
   running maximum, denominator and output vector. One simdgroup handles one
   partition of one KV head, and scores all 4 query heads that share that KV
   head, so each stored vector is read once, as MLX's `sdpa_vector` does.
2. `rkv_attn_hot` does the same for the FP16 hot window, in 4 partials per
   query head. It runs beside the first kernel.
3. `rkv_attn_merge` takes the global maximum, rescales and sums the
   partials, divides, and rotates the result back.

**Everything stays an integer.** What the cache stores is small integers:
codes, and INT8 pool rows. The matrix units multiply int8 by int8 exactly,
into int32, and faster than any product with a floating-point operand. So
the kernel never turns codes into levels:

- **The query** is scaled so that its largest element is 127 and split into
  three int8 pieces, `x = p0 + p1/128 + p2/16384`. The error is at most 2^-15
  of the scale, 2.4e-7 of the largest element. `rkv_append` prepares this
  once per head. The pieces of 4 query heads fill the 16 rows of one operand
  (4 stay empty).
- **A tile** is one block: 32 rows of 128 bytes in threadgroup memory, the raw
  codes. The row of a rescued token holds its INT8 pool row instead, so
  rescued tokens need no second pass.
- **Keys.** The scores of a tile are one integer product. A code `c` stands for
  the level `c − (2^b − 1)/2`, so the exact score is twice the product minus
  `2^b − 1` times the sum of the query, still an integer. The three pieces are
  then added up, multiplied by the token's scale, and `q·μ` is added for
  tokens that were not rescued.
- **Softmax.** One maximum per head for the whole partition.
- **Values.** The weights times the scales of the Values are split into three
  int8 pieces like the query. The products of all tiles are summed in int32,
  and turned into floating point once per partition.

A NaN or an infinity cannot be an int8. The query's scale, or the weight sum
of the partition, becomes NaN instead, so the output does too.

**Loads.** Memory limits the speed: the kernel must keep many loads on their
way. Each thread requests its share of a tile (codes, scales and up to 4 pool
rows) in one go, one tile ahead of the products. A branch around the
requests for pool rows costs more than reading rows that are not needed, so
they are always read.

**Partitions.** More partitions keep more GPU cores busy, but take longer to
merge. The measured best is 32 partitions up to 4K tokens, and above that
partitions of 128 tokens times the cube root of `n / 4096`. The merge uses four
simdgroups per query head.

**Other formats.** FP16 pool rows do not fit the integer tile. Their rows there
are zero, and a loop over the rescued tokens adds their part in floating
point. Groups of up to 8 query heads per KV head are handled 4 at a time.

Where the integer kernel cannot run, one of two kernels in
`rescuekv_attn.metal` takes its place, with the same partials:

- `rkv_attn_map`, on GPUs whose tensors are laid out differently from the
  M5's. It works a block of 32 tokens at a time without the matrix units, for
  1, 2 or 4 query heads per KV head
  ([D15](DECISIONS.md#d15-decode-attention-a-block-at-a-time)).
- `rkv_attn_map_tok`, for Lloyd-Max levels and everything else. It works one
  token at a time.

`rkv_attn_int8` reads the elements of its results by their place in the
cooperative tensor. A probe kernel (`int8_layout_probe`) checks that layout on
the GPU at startup. Benchmarks can force the other kernels with a profile
ending in `@block` or `@tok`.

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

Both caches run the same attention code (`mpp_attn.h`) on the GPU's matrix
units, through Metal 4 tensor operations (`MetalPerformancePrimitives`, a
header-only shader library). They differ in how a tile of 64 keys gets into
threadgroup memory:

- A simdgroup owns 16 query rows: 16 / G positions, rounded down, × the G
  query heads of one KV head. If G does not divide 16, the last rows stay
  empty (one of 16 for the 5 query heads per KV head of Qwen3-14B). For each
  tile it computes `S = Q·Kᵀ`, runs an online softmax, and accumulates
  `O += P·V`.
- The simdgroups of a threadgroup share the tile. A thread requests
  everything it needs for a tile before it uses any of it; with one load at a
  time, the kernel spends almost half its time waiting for memory.
- **FP16 rows** are copied, by 4 simdgroups.
- **Sealed blocks, chunks below 256 tokens** (`rkv_attn_prefill`): 8 simdgroups
  rebuild the tile from codes and pool rows, a quarter of a row per thread.
- **Sealed blocks, longer chunks** (`rkv_unpack`): a long chunk reads every
  tile many times, so the rows are rebuilt once. `rkv_unpack` writes the rows
  of as many KV heads as fit to a buffer in FP16, and the FP16 kernel runs on
  them. The buffer is borrowed: the model's feed-forward activations are idle
  during attention (`LayerIO::spare`). If not even one head fits, as beyond
  77,824 tokens on Qwen3-4B with chunks of 512, the other path is used.
- The keys may be split into up to 5 partitions, which `prefill_merge`
  combines, so that the last threadgroups of a launch leave no GPU core idle.
- The fast softmax path depends on the layout of the cooperative tensor
  fragments. A probe kernel (`prefill_layout_probe`) measures that layout on
  the GPU at startup. If it differs from the expected one, a generic path
  that asks the tensor for each element's coordinates is used instead.

### FP16 baseline (`fp16_attn.metal`)

The FP16 cache uses the same map, merge and prefill structure and the same
head sharing, with plain FP16 K and V and no rotation. It gets every
optimization that applies to it, and its own measured number of partitions
(16, or 20 below 2,560 tokens). Speed comparisons are therefore like for
like.

### Model kernels (`model.metal`)

The model kernels are:

- embedding lookup (`embed`) and RMSNorm (`rmsnorm`);
- Q/K RMSNorm with NEOX-style RoPE (`qk_norm_rope`);
- SwiGLU (`swiglu`);
- the matrix products: `matvec_q4k` and `matvec_q6k` for decode (one
  token, one simdgroup per weight row), and `gemm_tensor` for prefill and for
  F32 and F16 matrices, on the matrix units.

`gemm_tensor` multiplies 32 weight rows by 32 or 64 tokens per simdgroup.
The 2 or 4 simdgroups of a threadgroup share each tile of dequantized
weights, which divides the cost of dequantizing it. `to_half` first converts
the activations to FP16, once for all products with the same input.

The largest FP16 number is 65,504, and SwiGLU outputs can be larger:
Qwen3-8B reaches 103,221 in layer 2 when a prompt starts with "import". So
`swiglu` also writes a scale per token, 1 or the power of two that brings the
token's largest element below 32,768. `to_half` multiplies by it, and
`gemm_tensor` divides the product by it again, which is exact.

The output and down projections add their result into the residual stream
directly.

## Qwen3 runner

### Model file

`gguf.cpp` parses GGUF v2 and v3 and maps the file read-only (`mmap`). It
treats the file as hostile: every count, length, type, dimension, offset and
the alignment is checked, and sizes are multiplied with overflow checks. A
getter fails when a key holds another type than the one asked for.

`qwen3_config.cpp` then checks the model before anything is allocated. Every
shape and constant comes from the file: layer count, head counts, head size,
RoPE base, context length and the RMS epsilon. The file must hold exactly the
tensors of a Qwen3 model with the shapes this metadata implies, because the
kernels index memory by these numbers. Supported tensor types are F32, F16,
Q4_K and Q6_K; any other type stops the program and names the tensor. A model
with 1 to 8 query heads per KV head runs; another grouping is refused
here. When the file has no `output.weight`, the token embedding is reused.

`weights.cpp` wraps the page-aligned mapping in Metal buffers without
copying. When the file is larger than `maxBufferLength`, it is covered by
overlapping views, each large enough to hold any tensor whole.

### Tokenizer and sampler

`tokenizer.cpp` builds Qwen3's byte-level BPE from the vocabulary and merges
stored in the GGUF, with its own Unicode tables (`unicode_data.h` and
`nfc_data.h`, generated by `scripts/gen_unicode.swift` and
`scripts/gen_nfc.swift`):

- The text is normalized to NFC first (`nfc.cpp`), as Qwen's reference
  tokenizer does.
- The pairs of a word wait in a heap ordered by merge rank, so a word of n
  bytes takes O(n log n).
- `encode` is told which special tokens the text may produce: none, the
  user-defined ones such as `<think>`, or all of them.

`chat.cpp` writes the chat template. System and user text are encoded apart
from it, without control tokens, so a prompt that contains `<|im_end|>`
stays text and cannot open or close a turn. With `--raw` the prompt is sent
as it is, control tokens included. In a chat (`--chat`) every message adds
only its own tokens. What a thinking model wrote before `</think>` is cut out
of the cache when the next message comes, as Qwen's template asks: the cache
goes back to the start of the reply, and the answer alone is run again.

`sampler.cpp` does greedy decoding by default, and temperature, top-k and
top-p when asked. Without top-k it sorts only as much of the vocabulary as
top-p needs. A NaN logit is an error.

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
| `begin_forward(pos, n)` | a chunk of n tokens at positions `[pos, pos + n)` is about to be encoded; refused, without any change, if it does not start at the cache's length or does not fit |
| `encode_layer(cmd, layer, pos, n, io)` | append the layer's K and V and write the attention output |
| `wants_sync(layer)`, `on_sync(layer)`, `encode_resume(cmd, layer)` | split the forward when the CPU must read GPU results (the first τ) |
| `end_forward(pos, n)` | the chunk's last command buffer has completed |
| `allocated_bytes()`, `used_bytes()` | allocated size of every cache buffer, and bytes holding tokens now |
| `save()`, `restore(state)` | snapshot of the hot window and counters, to ask several questions after one document; never rewinds past a sealed block. `restore` refuses a state of another cache, and one whose tokens have been overwritten since |
| `truncate(n)` | drop the tokens from position n on |
| `write(sink)`, `read(source)` | the whole content, for a file |
| `reset()` | empty the cache |

### Going back

`truncate(n)` goes to any earlier length. What it leaves:

- **FP16 cache:** the first n tokens, exactly.
- **RescueKV, n in the hot window:** the same. Tokens that were sealed in the
  meantime stay sealed.
- **RescueKV, n in a sealed block:** the blocks before it are not touched, and
  attention reads them as before, bit for bit. The tokens left of the cut
  block, at most 31, return to the hot window with the values attention read
  for them, rounded to FP16. When the block is full again they are quantized a
  second time. For uniform codes of 2 to 4 bits this gives the same codes and
  scale again, except for vectors with a very uneven distribution.
- **The pool:** rows of dropped tokens are free again. A seal of several
  blocks numbers its rows KV head by KV head, so a cut can leave gaps; the rows
  behind them move up, and used rows stay one contiguous range.
- **Approximate:** the error histogram that sets τ keeps counting the dropped
  tokens, because their errors are not stored. When no sealed block is left,
  histogram, τ and Key mean start again as in a new cache.

### Saved files

`saved_cache.cpp` keeps a prompt's tokens and its cache in a file
(`--save-cache`), and fills a cache from it (`--load-cache`). Only used rows
are written: 32K tokens take 1.06 GB with the default profile. The part of the
new prompt that starts like the saved one is taken from the file, the rest of
the file's tokens are truncated away.

- `cache_file.cpp` writes a header with a format version, the content, and a
  64-bit checksum in which every changed word of 8 bytes shows. The file gets
  its name when it is complete, only its owner may read it, and it never
  replaces a file that is not a saved cache.
- The file names its model by a checksum over the GGUF's metadata and the
  start of every tensor, and its cache by the shape and the profile. The
  capacity may differ if the content fits.
- The checksum finds damage, not intent. So the cache also checks every number
  it later relies on: lengths, counters, scales, means, thresholds, and that
  each used pool row belongs to exactly one block. If anything is wrong the
  cache stays empty.

### Drafts

`speculative.cpp` makes the FP16 cache faster by guessing (`--draft N`). A
RescueKV cache beside it holds the same tokens. It costs less to read, so it
guesses the next tokens one after the other; then the FP16 cache runs all of
them in one forward, and the guesses are kept up to the first one that the FP16
cache would not have chosen.

- `PairedCache` appends the K and V of a forward to both caches and attends on
  the FP16 one. The RescueKV cache does not see its own guesses again: before
  the check it goes back to where it was, and takes the K and V of the check.
- The guesses use a copy of the sampler, so both draw the same random number
  for the same place. With `--temp 0` there is nothing to draw.
- The text is that of the FP16 cache up to rounding. Several tokens at once
  and one alone go through different kernels, whose last digits differ, so
  where two tokens are almost equally likely the other one can be chosen.
- At most 31 tokens are guessed at once. Going back that far never reaches a
  sealed block, so it is exact.

## Host runtime

`device.cpp` and `allocator.cpp` wrap metal-cpp:

- metal-cpp has no automatic reference counting. Objects are held in
  `NS::SharedPtr`, and each command-buffer scope has its own
  `NS::AutoreleasePool`.
- One `MTL::CommandQueue`, and one compute encoder per command buffer. Every
  dispatch waits for the ones before it, through a barrier, unless the caller
  marks it with `Cmd::overlap()`: then it may run together with the previous
  one. Products of one input, and the two halves of decode attention, do.
- Every buffer uses `MTL::ResourceStorageModeShared`. The CPU reads shared
  buffers only after their command buffer completes.
- Weights and cache sit in an `MTL::ResidencySet`, so macOS keeps them
  resident.
- Pipelines are cached by kernel name and function constants. The constants
  (`RKV_FC_*` in `shaders/common.h`) select bit widths, rotation, Lloyd-Max
  levels, the rescue trigger, the pool format and the group size, so each
  configuration gets a specialized kernel.
- GPU time is taken from `GPUStartTime` and `GPUEndTime` of each command
  buffer, not from wall clock. `Device::start_profile()` adds a GPU time stamp
  around every dispatch, for the time of each kernel within a step.
- The allocator counts the allocated bytes of every buffer by category and
  refuses a buffer larger than `maxBufferLength`. A buffer leaves the
  accounting and the residency set when its owner goes away.
- `cache_config.cpp` computes the size of every cache buffer from the
  model's dimensions, the profile and the capacity. The command-line program
  uses it to refuse a `--ctx` whose weights, cache and activations together
  exceed the GPU's `recommendedMaxWorkingSetSize`, before it allocates
  anything. It also refuses a `--ctx` beyond the model's trained context.
- The engine reports errors by throwing `rkv::Error`; only the programs print
  the message and exit.
- Two diagnostics: `RESCUEKV_GPU_TIMEOUT=<s>` exits with code 75 when a
  command buffer does not finish in time, and `RESCUEKV_GPU_TRACE=1` gives
  each dispatch its own encoder, so that report names the unfinished kernel.

Shaders are compiled at build time with `xcrun metal -fno-fast-math` into
`build/rescuekv.metallib`, using the newest Metal shading language standard
that compiles; `fast::exp` is called explicitly where it is wanted. A program
loads the file from `$RESCUEKV_METALLIB` if that is set, else from its own
folder, else from the build folder it was compiled in.

## Source map

| Path | Role |
|---|---|
| `src/main.cpp`, `src/options.*` | the `rescuekv` command-line program and its options |
| `src/device.*`, `src/allocator.*` | Metal device, command buffers, pipelines, buffers |
| `src/gguf.*` (P) | GGUF parser |
| `src/weights.*` | the file's tensors as zero-copy Metal buffers |
| `src/qwen3_config.*` (P) | model configuration, checked against every tensor |
| `src/qwen3.*` | Qwen3 forward pass |
| `src/tokenizer.*`, `src/nfc.*`, `src/utf8.h`, `src/unicode_data.h`, `src/nfc_data.h`, `src/chat.*`, `src/sampler.*` (P) | tokenizer, chat template and sampling |
| `src/cache_config.*` (P) | cache geometry and sizes, profiles, rescue policy |
| `src/planes.*` (P) | further bits: which blocks have them, where they are, which ones go first |
| `src/kv_cache.*` | the FP16 cache, the RescueKV cache and the fake-quantized cache |
| `src/cache_file.*` (P), `src/saved_cache.*` | saved caches: the file format, and a prompt with its cache in it |
| `src/speculative.*` | drafts by a RescueKV cache, checked by an FP16 cache |
| `src/ref/` (P) | plain C++ reference: quantizer, cache and model |
| `src/error.h`, `src/parse_num.h` (P) | the error type; numbers from text |
| `shaders/common.h` | definitions shared by host and shaders: layouts, argument structs, function constants |
| `shaders/rescuekv_append.metal` | append and seal |
| `shaders/rescuekv_decode.metal`, `shaders/int8_attn.h` | RescueKV decode attention in integers, hot window, merge |
| `shaders/rescuekv_attn.metal` | RescueKV prefill attention, and decode attention in floating point |
| `shaders/mpp_attn.h` | prefill attention on the matrix units, for both caches |
| `shaders/fp16_attn.metal` | FP16 baseline attention |
| `shaders/model.metal` | model kernels |
| `shaders/fakequant.metal` | fake quantization inside the FP16 cache, for the probe and for experiments |
| `tests/` | test runner and tests |
| `bench/probe.cpp` | `rescuekv_probe`: quantizer statistics and fake-quantized perplexity (phase 4) |
| `bench/eval.cpp`, `bench/evaluation.*` | `rescuekv_eval`: perplexity, top-1 agreement and KL against FP16; the long-context tasks of phase 7 |
| `bench/suite.cpp`, `bench/questions.*` (P) | its modes `suite` and `verdicts`: questions with known answers, and whether a cache is non-inferior to FP16 |
| `bench/compare.cpp`, `bench/stats.*` (P) | its mode `compare`: perplexity and KL with intervals; block bootstrap, exact tests, score intervals |
| `bench/kernels.cpp`, `bench/synth.h` | `rescuekv_kernels`: kernel and whole-step timings, time per kernel, clock and energy, repeatability, cache sizes |
| `bench/gpu_meter.*` | GPU clock and energy from macOS's own counters |
| `bench/lab_profile.*` (P), `bench/lab_cache.*` | `lab:` profiles: other quantizers and other choices of what stays exact, inside the FP16 cache, with the size a packed cache would have |
| `bench/bench_util.*` (P), `bench/machine.*` | result files, arguments and scoring; hashes and the state of the Mac during a run |
| `scripts/` | preflight check, one-command reproduction, Ollama reference, table generator, Unicode tables |

(P): needs no Metal and builds on any machine with a C++20 compiler.

## How correctness is checked

Every GPU kernel is compared against the plain C++ reference in `src/ref/`.
`rescuekv_tests` has these groups (run one with
`./build/rescuekv_tests <group>`, list them with `--list`):

| Group | What it checks |
|---|---|
| `gguf` (P) | valid, broken and truncated files; value types; every tensor's shape against the metadata |
| `tokenizer` (P) | merges against their definition, long words, special tokens by level, chat text that contains control tokens, broken vocabularies, NFC against test vectors and against the system's ICU |
| `sampler`, `policy`, `options` (P) | broken logits, sampling frequencies; attention plans, cache sizes, profile keys; command-line values |
| `planes` (P) | further bits over random fills, cuts and moves: no cell is used twice, no short code is ever overwritten, a full cache keeps its spare cells, bad shapes are refused |
| `bench` (P), `machine` | result files that cannot be overwritten or mixed, arguments, profile names, scoring; hashes |
| `stats`, `questions`, `lab` (P) | intervals and tests against known values; documents, problems and replies of the question suite; sizes and choices of experimental profiles |
| `fuzz` (P) | mutated GGUF files and texts: each is accepted or refused, never a crash |
| `ref` (P) | pack/unpack round trip, rotation round trip, Gaussian quantizer error, nested codes, seal and lookup, rescue keys, overflow, NaN and infinity, threshold quantiles, attention invariance under rotation |
| `metal` | device information; FP16 attention kernels against the reference; the clock and energy counters |
| `model` | GGUF loading, matrix kernels in every type and head grouping, activations beyond FP16, norm/RoPE/attention kernels, whole forward pass against the CPU model |
| `ollama` | tokenizer token counts and the first greedy token against a running Ollama (tests only, never at run time) |
| `probe` | fake quantization against the reference, overflow counting, rescue calibration |
| `seal` | append, seal codes and rescue decisions against the reference, overflow bounds, which vectors keep a row on overflow, NaN and infinity, a statistics-only pass that writes nothing else, determinism over 50 runs, seal time |
| `attn` | decode and prefill attention against the reference, long contexts, extreme inputs, partitions, 1 to 8 query heads per KV head, all three decode kernels, both tensor layouts, further bits, repeatability, snapshot restore, 100% rescue against the FP16 kernel |
| `cache` | NaN and infinity through a whole cache, states that must be refused, refused chunks, computed sizes against allocated ones |
| `cache_ops` | random sequences of append, prefill, save, restore, truncate, reset and moves between caches: after each step the whole history against a copy on the CPU, and each output against attention over that copy |
| `cache_file` (P), `saved_cache` | saved files: damaged, foreign and hostile ones are refused, good ones continue bit for bit |
| `speculative` | the output with drafts is that of the FP16 cache alone; the cache that drafts stays its exact follower |
| `lab_cache` | the experimental quantizers on the GPU against the reference |

The groups marked (P) need neither a GPU nor a model. They are also built as
`rescuekv_portable_tests`. Configured with `-DRESCUEKV_PORTABLE=ON`, or on a
machine that is not a Mac, only that program and its parts are built.
`-DRESCUEKV_SANITIZE=ON` adds AddressSanitizer and UBSan. The fuzzer is
deterministic: `RESCUEKV_FUZZ_CASES` sets the number of cases and
`RESCUEKV_FUZZ_SEED` the seed. The random tests of `cache_ops` and
`saved_cache` read the same variables.

The other groups need the model: set `RESCUEKV_GGUF=<file.gguf>`, or
`RESCUEKV_TAG=<ollama tag>` to read the file behind an Ollama tag (default
`qwen3:4b-instruct-2507-q4_K_M`). The `ollama` group needs Ollama running on
port 11434, or the port in `RESCUEKV_OLLAMA_PORT`.

The GPU groups are also run under Metal's validation layers, with faults in
a shader ending the run. One check has to be switched off for that,
`MTL_SHADER_VALIDATION_RESOURCE_USAGE=0`: with it, macOS 27.0 computes wrong
results now and then in large instrumented kernels
([D30](DECISIONS.md#d30-one-check-of-the-validation-layers-is-switched-off)).
The bounds checks stay on. `rescuekv_kernels repeat` runs the same step many
times and compares every bit.
