# RescueKV: a 3-bit KV cache with error-triggered rescue, on Metal

RescueKV-Metal is a standalone C++20 and Metal inference engine for Qwen3
models in GGUF files. Its KV cache keeps most Keys and Values in 3 bits.
When a block of 32 tokens leaves the FP16 hot window, one GPU dispatch
quantizes every vector and measures each vector's reconstruction error
while it is still in registers. It then copies the worst ones into a pool
of higher-precision rows: by default 5% of tokens, as INT8 rows, or
optionally FP16 rows. Attention reads the 3-bit blocks, the pool and the
hot window as one stream, in fused kernels.

The engine links only Apple's Metal, Foundation and QuartzCore frameworks,
through the metal-cpp headers, plus the C++ standard library. It reads the
model in place, read-only, for example from Ollama's model folder.

> **Status: research prototype.** All 8 phases of the design are done.
> With the default pool, the cache is 4.47× smaller than FP16 at +0.09%
> perplexity. With the decode kernel written after phase 8, a 32K decode
> step is 1.33× faster than with the FP16 cache; prefill is 4–13% slower.
> [RESULTS.md](RESULTS.md) has every number.

## Documents

| Document | Content |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | the cache format, the rescue policy, the kernels and the runtime |
| [RESULTS.md](RESULTS.md) | every measurement, the phase gates, and the raw files behind them |
| [DECISIONS.md](DECISIONS.md) | why things are the way they are |
| [`results/`](results/) | raw CSV and text output of every run |

## Results so far

Measured on Qwen3-4B-Instruct-2507 (Q4_K_M), on an Apple M5 MacBook Air
(10-core GPU, 24 GB, macOS 27.0). Both RescueKV columns use K3/V3 with
rotation, L2 rescue and centered Keys, and take the same memory. They
differ in the pool:

- 2.5% of tokens in FP16 rows: the default while the results were
  measured.
- 5% of tokens in INT8 rows: the default since
  [D14](DECISIONS.md#d14-default-pool-5-of-tokens-in-int8-rows). It was
  not run through the long-context tasks.

The three speed rows were measured after phase 8, with the block decode
kernel ([D15](DECISIONS.md#d15-decode-attention-a-block-at-a-time)). Times
vary between runs on this fanless machine; each ratio compares caches timed
in the same rounds.

| | FP16 cache | RescueKV, 2.5% FP16 pool | RescueKV, 5% INT8 pool (default) |
|---|---|---|---|
| KV cache allocated, 32K context | 4,832 MB | 1,080 MB (4.47× smaller) | 1,082 MB (4.47× smaller) |
| Perplexity on 32,767 tokens of text | 6.6551 | 6.6780 (+0.34%) | 6.6613 (+0.09%) |
| Top-1 agreement with FP16, mean KL divergence | | 95.4%, 0.018 nats | 95.6%, 0.017 nats |
| Multi-hop / multi-needle retrieval, 16K, 50 samples each | 100% / 100% | 100% / 100% | not run |
| Multi-hop / multi-needle retrieval, 32K, 50 samples each | 96% / 100% | 90% / 100% | not run |
| Decode attention kernel alone, one layer, 32K | 1.107 ms | 0.464 ms (2.38× faster) | 0.486 ms (2.28× faster) |
| Whole decode step, 32K | 90.8 ms (11.0 tokens/s) | 63.6 ms (15.7 tokens/s), 1.43× | 68.2 ms (14.7 tokens/s), 1.33× |
| Prefill chunk of 512 tokens, 32K | 3,193 ms | 3,584 ms (12% longer) | 3,614 ms (13% longer) |

- The 32K multi-hop result of the 2.5% FP16 pool misses the target of at
  most 3 points below FP16. RescueKV lost 4 samples and gained 1, out of
  50 (McNemar p = 0.375).
- Error-triggered rescue helps, modestly. At the same 2.5% budget it gives
  +0.34% perplexity, against +0.76% for random rescue and +0.90% for the
  small-norm rule of OTT. With no rescue at all, the result is +2.68%.
- Pool overflow was 0 in every reported run. A first whole-model timing
  run, on caches filled with synthetic data, overflowed and was discarded
  ([D13](DECISIONS.md#d13-whole-model-timings-on-real-text)).
- Without Key centering, 3-bit Keys break this model: perplexity is 21.4%
  higher, even with rotation and rescue. Centering is an addition to the
  original design.
- The 5% pool of INT8 rows (`--rho 0.05 --pool int8`) takes the same
  memory as the 2.5% FP16 pool and scores better: +0.09% perplexity
  against +0.34%. With the block decode kernel its decode steps take 1–7%
  longer. It became the default after phase 8.
- 4-bit Keys with centering cut the mean KL to a third of the 2.5% FP16
  pool's, at 4.01× smaller instead of 4.48×.
- With the decode kernel written after phase 8, RescueKV saves both
  memory and decode time on this machine
  ([D15](DECISIONS.md#d15-decode-attention-a-block-at-a-time)).
  - Timed alone at 32K, the decode kernel is 2.28× faster than FP16's in
    one layer, and 1.76× over all 36 layers.
  - A whole decode step is 1.04× faster than with the FP16 cache at 4K,
    1.33× at 32K and 1.35× at 64K. Equal bandwidth would allow
    1.18–2.64×.
  - Prefill chunks take 4–13% longer.
  - In phase 8 the per-token kernel was faster than FP16's only when
    timed alone (1.31×); a whole decode step ran at 0.94–1.02× FP16's
    speed ([phase 8 gate](RESULTS.md#phase-8-gate)).
  - On the same machine, Ollama's q4_0 cache decodes 1.32× faster than
    its own f16 cache at 32K.
  - The timings are in
    [RESULTS.md](RESULTS.md#after-phase-8-decode-a-block-at-a-time).

## How it works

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

- **Rotation.** Every stored vector and every query is multiplied by a
  sign-randomized Hadamard matrix. Outlier coordinates spread out, so fixed
  3-bit levels fit every coordinate.
- **Quantizer.** 8 uniform levels and one FP16 scale per vector. Keys use a
  scale that keeps `q·k` unbiased.
- **Key centering.** A per-head mean is subtracted from each Key before
  quantizing and added back in attention.
- **Rescue.** A token is rescued when its reconstruction error exceeds a
  threshold τ. τ is set per layer and stream from the errors seen so far,
  and paced so that the fixed pool never overflows. The first 32 tokens are
  always rescued.
- **Lookup.** A bitmask per 32-token block says which tokens live in the
  pool, and a popcount gives each one's slot.
- **Kernels.** Decode attention follows the Flash-Decoding design. Prefill
  attention and the prefill matrix products run on the GPU's matrix units
  (Metal 4 tensor operations). The FP16 baseline uses the same structure,
  so comparisons are like for like.

Size per stored element: `b + 16/128 + 64/(32·128) + 16ρ` bits for b-bit
codes and a rescue rate ρ with FP16 pool rows, or `+ ρ(8 + 16/128)` with
INT8 pool rows. That is 3.55 bits for the default profile (5% INT8 pool),
4.51× less than FP16, and 3.54 bits with a 2.5% FP16 pool.
[ARCHITECTURE.md](ARCHITECTURE.md) has the details.

## Requirements

- A Mac whose GPU supports Metal 4. The engine checks at startup. Only an
  Apple M5 with macOS 27.0 has been tested.
- Xcode or its command line tools, with the Metal toolchain. If
  `xcrun metal` is missing, run
  `xcodebuild -downloadComponent MetalToolchain`.
- CMake 3.24 or later, for example from `brew install cmake`.
- The metal-cpp headers for your SDK, from
  <https://developer.apple.com/metal/cpp/>. Version 27.0.1 was used here.
  They are not part of this repository.
- A Qwen3 model in GGUF format, described in the next section.

`scripts/preflight.sh [--metal-cpp DIR]` checks all of these and prints
what is missing. It installs nothing.

## Getting a model

The engine reads any Qwen3 GGUF file whose tensors are F32, F16, Q4_K or
Q6_K. A Q4_K_M file contains only those types. Any other type stops the
program and names the tensor. Only `qwen3:4b-instruct-2507-q4_K_M` has
been tested.

With [Ollama](https://ollama.com), pull the model, then point `MODEL` at
its file. The engine only reads it:

```sh
ollama pull qwen3:4b-instruct-2507-q4_K_M
M=~/.ollama/models/manifests/registry.ollama.ai/library/qwen3/4b-instruct-2507-q4_K_M
MODEL=~/.ollama/models/blobs/$(grep -o '"application/vnd.ollama.image.model","digest":"sha256:[0-9a-f]*' "$M" | sed 's/.*sha256:/sha256-/')
```

## Build

From the repository root:

```sh
cmake -B build -DMETAL_CPP_DIR=/path/to/metal-cpp
cmake --build build -j
```

The build type defaults to Release. The build picks the newest Metal
shading language version that compiles (4.1 here), compiles the shaders
into `build/rescuekv.metallib`, and has no warnings. It produces these
programs:

| Program | Purpose |
|---|---|
| `build/rescuekv` | generate text with the RescueKV or the FP16 cache |
| `build/rescuekv_tests` | unit and kernel tests against the plain C++ reference in `src/ref/` |
| `build/rescuekv_probe` | phase 4: K and V statistics, and perplexity with fake quantization |
| `build/rescuekv_eval` | phase 7: perplexity, top-1 agreement and KL against FP16; long-context tasks |
| `build/rescuekv_kernels` | phase 8: kernel and whole-step GPU timings, and cache sizes |

## Run

```sh
./build/rescuekv --model "$MODEL" --ctx 32768 --stats \
    --prompt "Explain how a KV cache works during text generation."

# The same prompt with the FP16 baseline cache
./build/rescuekv --model "$MODEL" --ctx 32768 --stats --cache fp16 \
    --prompt "Explain how a KV cache works during text generation."
```

The prompt is wrapped in Qwen3's chat template unless `--raw` is given.
The generated text goes to standard output, and the statistics go to
standard error. For example:

```
cache: rescuekv K3/V3 rot l2 5% int8-pool ctrK, capacity 32768 tokens, 274 used
cache allocated: 1032.0 MiB (FP16 for the same capacity: 4608.0 MiB, ratio 4.47x); in use 16.3 MiB
K: sealed 64512 vectors, rescued 13602 (21.08%), overflow 0, pool 13095 rows per layer
V: sealed 64512 vectors, rescued 11158 (17.30%), overflow 0, pool 13095 rows per layer
GPU memory: 3.67 GB allocated, recommendedMaxWorkingSetSize 19.07 GB, maxBufferLength 14.30 GB
```

With a prompt this short, one sealed token in seven is one of the 32
sinks, which are always rescued. On long contexts the rescued share
settles near 4.5%.

| Option | Meaning | Default |
|---|---|---|
| `--model FILE` | the GGUF file | required |
| `--prompt TEXT` | the user message | required |
| `--ctx N` | cache capacity in tokens. Allocated once, so memory depends on N, not on the prompt | 4096 |
| `--n-predict N` | tokens to generate | 256 |
| `--system TEXT` | system message for the chat template | none |
| `--raw` | send the prompt as is, without the chat template | off |
| `--temp T`, `--top-k K`, `--top-p P`, `--seed S` | sampling | greedy |
| `--cache rescuekv\|fp16` | which KV cache | `rescuekv` |
| `--kbits 3\|4\|8`, `--vbits 3\|4\|8` | bits per Key and Value code | 3, 3 |
| `--rotate on\|off` | Hadamard rotation of every stored vector | on |
| `--rescue none\|l2\|norm\|random` | rescue trigger: error, small Key norm, random or none | `l2` |
| `--rho R` | pool size, as a share of tokens | 0.05 |
| `--pool fp16\|int8` | pool row format | `int8` |
| `--center k\|none` | subtract a per-head Key mean before quantizing | `k` |
| `--stats` | print cache size, rescue counters and timings | off |

The program refuses a `--ctx` whose weights, cache and activations do not
fit the GPU's recommended working set.

## Test

The tests find the model through `RESCUEKV_GGUF=<file.gguf>`, or through
an Ollama tag in `RESCUEKV_TAG`. The default tag is
`qwen3:4b-instruct-2507-q4_K_M`, read from Ollama's manifest.

```sh
./build/rescuekv_tests --list                          # the test groups
./build/rescuekv_tests ref metal model probe seal attn # everything except the Ollama checks
./build/rescuekv_tests                                 # all groups
```

The `ollama` group compares the tokenizer and the first generated token
with a running Ollama on port 11434, or the port in
`RESCUEKV_OLLAMA_PORT`. It fails if no server answers. To check the kernels
under Metal's validation layers, prefix the command with
`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`.

## Evaluate and benchmark

The quality runs use the zsh manual as text. On the test machine its
SHA-256 was `e7f50da3…dd7d`. Another macOS version may give a different
text.

```sh
MANWIDTH=80 man zshall | col -b > build/zshall.txt
shasum -a 256 build/zshall.txt

# Perplexity, top-1 agreement and KL against FP16, on 32K tokens
./build/rescuekv_eval ppl --model "$MODEL" --text build/zshall.txt \
    --profiles k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-none-ctrk

# Multi-hop and multi-needle retrieval at 16K and 32K, then the summary with flips
./build/rescuekv_eval tasks --model "$MODEL" --text build/zshall.txt --ctx 16384,32768 --samples 50
./build/rescuekv_eval summary

# Cache sizes, attention kernel timings (one layer, then all 36), whole-step timings
./build/rescuekv_kernels sizes --model "$MODEL"
./build/rescuekv_kernels attn
./build/rescuekv_kernels attn --layers 36 --ctx 16384,32768,65536 --chunk 1 \
    --out results/kernels_attn_36layers.csv
./build/rescuekv_kernels e2e --model "$MODEL" --text build/zshall.txt
```

A profile name lists dash-separated fields:

- `k<bits>` and `v<bits>`, with `lm` appended for Lloyd-Max levels;
- `rot` or `norot`;
- a trigger: `none`, `l2`, `norm` or `rand`;
- the pool size in percent;
- optionally `int8` for INT8 pool rows;
- optionally `ctrk` for centered Keys.

For example: `k3-v3-rot-l2-5-int8-ctrk` is the default profile,
`k3-v3-rot-l2-2.5-ctrk` the previous one, and `k4-v3-rot-l2-2` is
ablation A7.

In `rescuekv_kernels`, a profile ending in `@tok` decodes with the
per-token kernel of phase 6 instead of the block kernel, and `--parts`
sets the number of decode partials (default 64):

```sh
./build/rescuekv_kernels attn --chunk 1 --profiles k3-v3-rot-l2-5-int8-ctrk,k3-v3-rot-l2-5-int8-ctrk@tok
```

Every program writes CSV files with provenance comments to `results/`.
Each program's options are described at the top of its source file in
`bench/`.

### Reproducing everything

```sh
scripts/reproduce.sh [--metal-cpp DIR] [--model GGUF] [--skip-probe] [--skip-tasks] [--skip-ollama]
```

The script:

1. builds the engine, runs the tests, and runs them again under Metal's
   validation layers;
2. regenerates the text and checks its SHA-256;
3. reruns the phase 4 probe, the phase 7 evaluation and the phase 8
   timings, with the decode kernel phase 8 measured;
4. times the block decode kernel against that kernel.

It takes roughly 12.5 hours on the test machine, about 5 of them for the
long-context tasks. It keeps the Mac awake with `caffeinate`. Run it on
mains power.

`scripts/tables.sh` prints the result tables from the CSV files.
`scripts/ollama_ref.sh` runs only the Ollama speed reference. It starts its
own server on port 11500 and stops only that server.

## Environment variables

| Variable | Effect |
|---|---|
| `RESCUEKV_GGUF` | model file for the tests |
| `RESCUEKV_TAG` | Ollama tag whose model file the tests read (default `qwen3:4b-instruct-2507-q4_K_M`) |
| `RESCUEKV_OLLAMA_PORT` | port of the Ollama server for the `ollama` tests (default 11434) |
| `RESCUEKV_METALLIB` | path of the compiled shaders (default: the one in the build folder) |
| `RESCUEKV_MAX_BUFFER` | a smaller buffer limit for the weight views, to test how files larger than `maxBufferLength` are split |
| `RESCUEKV_GPU_TIMEOUT=<s>` | exit with code 75 when a command buffer has not finished after s seconds |
| `RESCUEKV_GPU_TRACE=1` | give every dispatch its own encoder, so a timeout names the unfinished kernel |

## Repository layout

```
src/            engine: device, allocator, GGUF, tokenizer, sampler, Qwen3, KV caches
src/ref/        plain C++ reference for the quantizer, the cache and the model
shaders/        Metal kernels: append and seal, attention, model kernels
tests/          test runner and tests
bench/          probe, evaluation and benchmark programs
scripts/        preflight check, reproduction, Ollama reference, tables
results/        raw output of every run
```

## Known limits

- **No rewinding past sealed blocks.** Pool rows come from a bump counter,
  and a sealed block's FP16 rows are gone. The cache supports `reset()`,
  and `save()`/`restore()` of the hot window and counters, which the
  evaluation uses to ask two questions after one document. There is no
  truncate-to-length, so a client cannot roll back generated tokens beyond
  the hot window.
- **Key centering is an addition to the design.** By the design's own
  rule, phase 4 picked K8/V3 (2.65× smaller), because 3-bit Keys broke the
  model even with rotation and rescue. Centering the Keys made K3/V3 pass.
  See [DECISIONS.md](DECISIONS.md#d2-profile-k3v3-with-key-centering).
- **Matrix units are used before phase 8.** The design suggested leaving
  them until after phase 8. Prefill attention and the prefill matrix
  products use them now, with FP16 inputs. Because of that, prefill
  attention is accurate to about 1e-3 relative to a float reference, while
  decode attention stays below 2e-6. Prefill misses the design's 1e-3
  accuracy gate in two checks. FP16 inputs were kept, and the miss is
  documented ([D7](DECISIONS.md#d7-prefill-accuracy)).
- **Decode is still limited by GPU work, not by memory.** The block
  decode kernel reads 4.5× fewer bytes than FP16's, but inside the model
  at about a third of the rate, and it loses more speed than FP16's when
  the GPU has been busy for a while. A 32K decode step is 1.33× faster
  than with the FP16 cache, against a ceiling of 2.06× at equal
  bandwidth. Prefill chunks take 4–13% longer than FP16's.
- **Sleep and power state.** On a Mac left alone, macOS alternates between
  sleep, which pauses a run, and background wakes in which the GPU ran at
  about half speed. The evaluation and benchmark programs block idle sleep
  themselves, and timings are taken only with the Mac fully awake, on
  mains power ([D10](DECISIONS.md#d10-sleep-not-gpu-hangs)).
- **Scope.**
  - One model was tested: Qwen3-4B-Instruct-2507, Q4_K_M. Its native
    context is 262,144 tokens, so 64K needs no YaRN.
  - Batch size is 1.
  - Weights must be Q4_K, Q6_K, F16 or F32.
  - Quality is measured on one English text and on synthetic retrieval
    tasks, at 16K and 32K. 64K will be timed but is not evaluated for
    quality.
- **Tokenizer check.** Ollama 0.40.25 does not return prompt token ids. The
  tokenizer was checked against Ollama's prompt token count at every
  character-boundary prefix of 50 strings, with no difference. The first
  greedy token matches Ollama on 20 of 20 prompts, with log-probability
  differences of at most 0.041
  ([D8](DECISIONS.md#d8-tokenizer-check-without-token-ids)).

## Related work

RescueKV is not related to DeltaKV (arXiv 2602.08005), a different method that stores tokens as residuals against earlier reference tokens.

## References

1. Su et al., *Accurate KV Cache Quantization with Outlier Tokens Tracing* (OTT), ACL 2025. https://aclanthology.org/2025.acl-long.631 (arXiv:2505.10938)
2. Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*, NeurIPS 2024. arXiv:2401.18079
3. Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024. arXiv:2402.02750
4. Bergach, *When Quantization Is Free: An int4 KV Cache That Outruns fp16 on Apple Silicon*, 2026. arXiv:2605.05699
5. Zandieh, Daliri, Hadian, Mirrokni, *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*. arXiv:2504.19874
6. turboquant-mlx, https://github.com/arozanov/turboquant-mlx, and the llama.cpp TurboQuant discussion, https://github.com/ggml-org/llama.cpp/discussions/20969
7. Dao, Haziza, Massa, Sizov, *Flash-Decoding for long-context inference*, 2023. https://crfm.stanford.edu/2023/10/12/flashdecoding.html
8. Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, COLM 2024. arXiv:2404.06654
9. MLX, `mlx/backend/metal/kernels/sdpa_vector.h`, https://github.com/ml-explore/mlx; llama.cpp, https://github.com/ggml-org/llama.cpp
10. Apple, *Metal Shading Language Specification*, https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
11. Apple, *Metal Feature Set Tables*, https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
12. Apple, *metal-cpp*, https://developer.apple.com/metal/cpp/
13. Apple, *MetalPerformancePrimitives*, https://developer.apple.com/documentation/metalperformanceprimitives
14. Ollama API and FAQ, https://github.com/ollama/ollama/blob/main/docs/api.md, https://github.com/ollama/ollama/blob/main/docs/faq.md
