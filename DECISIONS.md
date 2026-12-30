# Decisions

This file records why the project is the way it is. Each entry says what
was decided, why, and what followed from it. Entries are added as the work
goes on. An entry is never rewritten; when a decision changes, a new entry
says so. Measured numbers are in [RESULTS.md](RESULTS.md), and the design
itself is in [ARCHITECTURE.md](ARCHITECTURE.md).

| ID | Decision | Date | Status |
|---|---|---|---|
| [D1](#d1-zero-dependencies) | Zero dependencies | 2026-12-26 | in force |
| [D2](#d2-profile-k3v3-with-key-centering) | Profile: K3/V3 with Key centering | 2026-12-27 | in force; its pool changed by D14 |
| [D3](#d3-quantizer-uniform-levels-and-two-scales) | Quantizer: uniform levels and two scales | 2026-12-26 | in force |
| [D4](#d4-rescue-threshold-paced-to-the-pool) | Rescue threshold paced to the pool | 2026-12-26 | in force |
| [D5](#d5-near-threshold-decisions-in-the-tests) | Near-threshold decisions in the tests | 2026-12-26 | in force |
| [D6](#d6-matrix-units-before-phase-8) | Matrix units before phase 8 | 2026-12-27 | in force |
| [D7](#d7-prefill-accuracy) | Prefill accuracy: FP16 inputs kept, miss documented | 2026-12-27 | in force |
| [D8](#d8-tokenizer-check-without-token-ids) | Tokenizer check without token ids | 2026-12-26 | in force |
| [D9](#d9-the-32k-multi-hop-miss-is-documented-not-rerun) | The 32K multi-hop miss is documented, not rerun | 2026-12-27 | in force |
| [D10](#d10-sleep-not-gpu-hangs) | Sleep, not GPU hangs | 2026-12-27 | in force |
| [D11](#d11-the-name-rescuekv) | The name RescueKV | 2026-12-27 | done |
| [D12](#d12-documentation) | Documentation | 2026-12-27 | in force |
| [D13](#d13-whole-model-timings-on-real-text) | Whole-model timings on real text | 2026-12-27 | in force |
| [D14](#d14-default-pool-5-of-tokens-in-int8-rows) | Default pool: 5% of tokens in INT8 rows | 2026-12-27 | in force |
| [D15](#d15-decode-attention-a-block-at-a-time) | Decode attention a block at a time | 2026-12-27 | in force |
| [D16](#d16-model-files-are-checked-before-the-gpu-sees-them) | Model files are checked before the GPU sees them | 2026-12-29 | in force |
| [D17](#d17-prompt-text-cannot-become-control-tokens) | Prompt text cannot become control tokens | 2026-12-29 | in force |
| [D18](#d18-the-tokenizer-normalizes-to-nfc) | The tokenizer normalizes to NFC | 2026-12-29 | in force |
| [D19](#d19-errors-are-thrown-and-memory-is-counted-first) | Errors are thrown, and memory is counted first | 2026-12-29 | in force |
| [D20](#d20-a-nan-or-an-infinity-cannot-hide-in-the-cache) | A NaN or an infinity cannot hide in the cache | 2026-12-29 | in force |
| [D21](#d21-a-seal-in-three-passes) | A seal in three passes | 2026-12-29 | in force |
| [D22](#d22-activations-beyond-fp16) | Activations beyond FP16 | 2026-12-29 | in force |
| [D23](#d23-a-portable-part-a-fuzzer-and-strict-validation) | A portable part, a fuzzer and strict validation | 2026-12-29 | in force |
| [D24](#d24-result-files-are-never-overwritten-or-mixed) | Result files are never overwritten or mixed | 2026-12-29 | in force |

## D1. Zero dependencies

*2026-12-26. A rule of the original design.*

**Decision.** The engine links only Apple's Metal, Foundation and
QuartzCore frameworks, through the metal-cpp headers, plus the C++
standard library. MLX, ggml, PyTorch, GoogleTest and Python are not used.
The GGUF parser, the tokenizer, its Unicode tables and the test runner are
written here. The metal-cpp headers are not copied into the repository;
the build takes their location as `METAL_CPP_DIR`.

**Why.** Every kernel and every measured number can be traced to code in
this repository.

**What followed.** Ollama is used by the tests, to check the tokenizer, and
as an outside speed reference. It is never used at run time. The model file
is read in place, read-only.

## D2. Profile: K3/V3 with Key centering

*2026-12-27. Chosen by the project owner after the phase 4 probe.*

**Context.** The design's rule takes the first of four profiles that meets
the perplexity target (at most 1% above FP16) in the phase 4 probe:

1. K3/V3 without rotation: +51,304%.
2. K3/V3 with rotation: +21.57%.
3. K4/V3 with rotation: +2.29%.
4. K8/V3 with rotation: −0.25%. This one passes, but it makes the cache
   only 2.65× smaller, not the 4.5× the design aimed for.

**Finding.** Keys carry a large shared component per head: 46% of a head's
energy sits in 4 fixed channels. A per-vector scale spends its few levels
on that shared part. Subtracting a per-head mean before quantizing made
3-bit Keys pass: +0.15% with L2 rescue at 2.5%.

**Decision.** The default profile is K3/V3 with rotation, L2 rescue of
2.5% and centered Keys: 3.54 bits per element, 4.52× smaller by the design
formula.

Details:

- The mean μ is computed once per layer, at the first seal, from at most
  the first 511 positions. Position 0, the attention sink, is left out.
- Values are not centered. They show no dominant shared channel: the top 4
  channels hold 13% of a head's energy. After rotation, their 3-bit error
  is already the Gaussian 0.19.

**What followed.**

- Centering is an addition to the original design, and every document
  says so.
- The ablations of phase 7 run as the design specifies, and those with
  rotation run again with centered Keys. That way the design's own
  question, whether rotation and rescue add up, is answered on its own
  terms.

## D3. Quantizer: uniform levels and two scales

*2026-12-26.*

**Decision.**

- Uniform levels with a step of 0.5865σ, where σ is the vector's RMS.
- One FP16 scale per vector: `‖x‖²/(x·c)` for Keys, and the least-squares
  scale `(x·c)/(c·c)` for Values.
- The error `‖x − s·c‖₂` is computed with the scale already rounded to
  FP16.

**Why.**

- **Levels.** After rotation the coordinates are close to Gaussian, and
  0.5865σ is the best uniform step for 8 levels on a Gaussian. Lloyd-Max
  levels were tested in phase 4. With centered 3-bit Keys they did no
  better (+0.26% against +0.15%), so uniform levels, which need no
  codebook, are the default. Lloyd-Max remains an option.
- **Key scale.** It makes the reconstruction's projection on x equal x
  itself (`x·x̂ = ‖x‖²`), so scores are not shrunk on average. The
  least-squares scale shrinks that projection by about 3.6% (0.964 in the
  tests), which would flatten the softmax. For Values, least squares gives
  the smallest output error.
- **Error after rounding.** The rescue decision then judges exactly the
  vector that attention will read.

## D4. Rescue threshold paced to the pool

*2026-12-26.*

**Context.** The pool is allocated once: ρ × capacity rows per layer and
stream. The threshold τ must rescue the worst tokens without running out
of rows before the cache is full.

**What was tried.**

1. τ as a quantile of all errors seen so far. The pool overflowed in all
   four probe profiles, by 1,860 to 5,373 rows
   (`results/probe_ppl_unpaced.txt`).
2. Pacing over the remaining pool. It still overflowed 11 times.
3. The final rule: the target rate is `(0.9 × slots − used) / tokens
   still to seal`, and τ is that quantile of the error histogram, updated
   after every seal.

**Decision.** Rule 3. On top of it:

- The first seal of each layer runs a statistics-only pass, so τ starts
  from real data.
- The first 32 tokens (attention sinks) are always rescued, and they count
  toward the budget.
- 10% of the pool is kept as a margin.

**What followed.**

- Overflow was 0 in every reported run.
- The rescue rate lands a little under ρ: 2.31% of Keys and 2.22% of
  Values at 32K with ρ = 2.5%.
- The first seal of each layer costs one mid-forward sync, once per
  cache.

## D5. Near-threshold decisions in the tests

*2026-12-26. A test tolerance, not a gate.*

**Context.** The GPU and the CPU reference sum in different orders.

- A token whose error lies within a hair of τ can be rescued by one and
  not by the other.
- A code can flip at a level boundary.

**Decision.**

- The tests count rescue decisions within 2% of τ separately, and allow
  them for at most 0.1% of vectors.
- Decisions farther from τ must match exactly.
- Codes must match for at least 99.9% of values, the phase 5 gate.

**Measured.** No decision farther from τ ever differed. Within 2% of τ, at
most 4 decisions differed per configuration, out of about 500 rescues.

## D6. Matrix units before phase 8

*2026-12-27.*

**Context.** The design advised leaving the M5's matrix units (Metal 4
tensor operations) until after phase 8, because they do not help with
3-bit unpacking.

**Decision.** Prefill attention, for both caches, and the prefill matrix
products use them now, through `MetalPerformancePrimitives`, a header-only
shader library, so nothing is linked. Decode does not use them.

**Why.** Prefill dominates the run time of the phase 4 probe and the
phase 7 evaluation, which prefill hundreds of contexts of 16K to 32K
tokens. In a development measurement, the prefill matrix products went
from about 2.4 to about 4.65 TFLOPS. That measurement is not part of
`results/`.

**What followed.**

- The fast softmax path relies on how cooperative tensor fragments are
  laid out across threads, which the API leaves to the implementation. A
  probe kernel checks the layout at startup. If it differs, a generic path
  is used.
- Both caches use the same prefill structure, so prefill comparisons stay
  like for like.
- The matrix units take FP16 inputs, which limits prefill accuracy to
  about 1e-3 (D7).

## D7. Prefill accuracy

*2026-12-27. Decided by the project owner.*

**The gate.** Phase 6 asks for attention within 1e-3 (relative L2) of the
CPU reference on the same cache and, with 100% rescue, within 1e-3 of the
FP16 kernel.

**Measured.**

- **Decode** meets both by a wide margin: 4.5e-7 against the CPU, and
  4.5e-4 against the FP16 kernel. The block kernel that replaced it after
  phase 8 is 1.7e-6 from the CPU ([D15](#d15-decode-attention-a-block-at-a-time)).
- **Prefill, chosen profile:** 5.3–5.8e-4 against the CPU, within the gate.
- **Prefill, no rotation:** up to 1.14e-3 against the CPU.
- **Prefill, 100% rescue:** 1.50e-3 against the FP16 kernel.
- **The FP16 baseline's own prefill kernel** is 0.78–1.49e-3 away from the
  float reference.

**Cause.** Prefill feeds FP16 values to the matrix units: queries,
dequantized Keys and Values, and softmax weights. RescueKV works in the
rotated space, so its rounding differs from the FP16 kernel's.

**Status.**

- The tests check prefill against 3e-3.
- The design places prefill in phase 8, whose gate states no accuracy
  limit. The phase 6 gate is met by the decode kernel.
- Whether prefill must also meet 1e-3 was left open, with two options:
  1. Accept FP16 inputs for prefill, and keep this note.
  2. Hold prefill to 1e-3. That needs float inputs, at a cost in prefill
     speed.

**Decision.** Option 1. Prefill keeps FP16 inputs on the matrix units. The
miss stays documented here and in [RESULTS.md](RESULTS.md#phase-gates), and
the tests keep checking prefill against 3e-3.

## D8. Tokenizer check without token ids

*2026-12-26.*

**Context.** The phase 3 gate asks for token ids that match Ollama on 50
strings. Ollama 0.40.25 does not return prompt token ids.

**Decision.** Compare instead:

- the prompt token count that Ollama reports (`prompt_eval_count`), at
  every character-boundary prefix of each string: 1,622 prefixes, 0
  differences;
- that `decode(encode(s)) = s`, for all 50 strings;
- the first greedy token, on 20 prompts: 20 match, with log-probability
  differences of at most 0.041.

Counts that match at every prefix are strong evidence that the two
tokenizations are the same, though not a proof.

## D9. The 32K multi-hop miss is documented, not rerun

*2026-12-27. Decided by the project owner.*

**Result.** RescueKV scored 6 points below FP16 on multi-hop tracing at
32K, against a limit of 3 points. It lost 4 samples and gained 1, out of
50, with a McNemar exact p of 0.375.

**Options.** Rerun with more samples to tell a real loss from noise, which
would take several hours on this machine, or document the miss, which the
phase 7 gate allows.

**Decision.** Document the miss, with the flips listed, and do not rerun.

## D10. Sleep, not GPU hangs

*2026-12-27.*

**What happened.**

- Three long runs stopped progressing for 15 to 17 minutes, with a command
  buffer unfinished. They looked like GPU hangs.
- `pmset -g log` showed a sleep period matching each one to the second.
- In the maintenance wakes in between, with the display off, the GPU ran
  at about half speed. A 32K prefill took 231–245 s, against 112–137 s
  fully awake.
- An earlier suspicion of thermal throttling came from runs in such wakes,
  and is not established.

**Decision.**

- The evaluation and benchmark programs hold an `NSProcessInfo` activity
  that blocks idle sleep. The timing modes also keep the display on.
- `scripts/reproduce.sh` runs under `caffeinate`.
- Timings are taken only with the Mac fully awake, on mains power.
- The GPU timeout (`RESCUEKV_GPU_TIMEOUT`) and trace (`RESCUEKV_GPU_TRACE`)
  modes stay, as diagnostics.

## D11. The name RescueKV

*2026-12-27.*

**Why.** The project's working name was the same as that of an unrelated
published method: *DeltaKV: Residual-Based KV Cache Compression via
Long-Range Similarity* (arXiv 2602.08005). That method stores tokens as
residuals against earlier reference tokens. This project stores no
residuals. What sets it apart is the error-triggered rescue, hence the
name RescueKV.

**What changed.**

- Every name was changed mechanically: namespaces, classes, kernels,
  programs, environment variables and files.
- By hand, the four-byte in-memory snapshot tag became `RKVC`. Snapshots
  are never written to disk, so nothing stored is invalidated.
- The old name remains only in citations of that paper and in the history
  before the rename.

**Check.** The tests give the same results, the generated text is
byte-identical for both caches, and the cache sizes are unchanged.

## D12. Documentation

*2026-12-27.*

**Decision.** The repository has four documents, each updated with every
change that affects it:

- [README.md](README.md): what the project is, and how to build and run it.
- [ARCHITECTURE.md](ARCHITECTURE.md): how it works.
- [RESULTS.md](RESULTS.md): what was measured.
- DECISIONS.md: why.

Raw results stay in `results/` as CSV and text files.

## D13. Whole-model timings on real text

*2026-12-27.*

**What happened.**

- The first run of `rescuekv_kernels e2e` filled each cache with synthetic
  activations, as the attention test does. It then timed a decode step and
  a 512-token prefill chunk of the real model on top.
- Every RescueKV row reported overflow, from 10,502 to 70,933 rows per
  profile and context.

**Why.**

- The count did not build up over runs: every run restores the rescue
  counters with the cache. Both rows of a profile showed the counters as the
  last prefill run left them.
- The fill itself did not overflow. The prefill chunk did: its thresholds
  had been set on the errors of synthetic data, which are not distributed
  like the model's.
- Real use did not overflow. The 200 RescueKV task runs, prefilled in the
  same 512-token chunks, and both perplexity passes had no overflow.

**Decision.**

- The run is discarded, because overflow must be 0 in every reported
  result. It is kept as `results/e2e_discarded.csv`.
- `e2e` fills each cache by running the model on the first `ctx` tokens of
  the zsh manual. The timed steps continue the text.
- It reports the counters after each kind of step, not once at the end.
- A 64-token FP16 cache runs in the same rounds as a reference. It does
  all the work of a step outside attention, so the attention share of a
  step, and any change of GPU speed during the run, can be read from the
  same run.
- The attention test keeps synthetic activations. It times the cache
  kernels alone, and it reported no overflow.

**Check.** The rerun reported overflow 0 in all 40 rows, after both kinds
of step.

## D14. Default pool: 5% of tokens in INT8 rows

*2026-12-27. Decided by the project owner.*

**Options.** Keep the pool of [D2](#d2-profile-k3v3-with-key-centering),
2.5% of tokens in FP16 rows, or rescue twice as many tokens into INT8 rows
(128 bytes plus one FP16 scale per row), which take the same memory.

**Data**, from phases 7 and 8:

| | 2.5% FP16 pool | 5% INT8 pool |
|---|---|---|
| Allocated cache at 32K | 1,080.2 MB | 1,082.1 MB |
| Perplexity (FP16: 6.6551) | 6.6780 (+0.34%) | 6.6613 (+0.09%) |
| Top-1 agreement, mean KL | 95.36%, 0.0181 | 95.56%, 0.0172 |
| Whole decode step at 32K | 80.4 ms | 82.9 ms |
| Prefill chunk of 512 tokens at 32K | 3,594 ms | 3,561 ms |

**Decision.** The 5% INT8 pool is the default: `--rho 0.05 --pool int8`,
profile `k3-v3-rot-l2-5-int8-ctrk`. The FP16 pool remains available with
`--rho 0.025 --pool fp16`.

**What follows.**

- The long-context tasks were run with the 2.5% FP16 pool only. The new
  default has not been through them.
- RESULTS.md names the pool of every result measured before this
  decision.
- With the block decode kernel of [D15](#d15-decode-attention-a-block-at-a-time),
  the 5% INT8 pool's decode steps take 1–7% longer than the 2.5% FP16
  pool's: 68.2 against 63.6 ms at 32K.

## D15. Decode attention a block at a time

*2026-12-27. The project owner asked for work on the decode kernel after
phase 8.*

**Problem.** The phase 6 decode kernel was limited by GPU work, not by
memory: timed alone at 32K, it read its cache at 35 GB/s, against
120 GB/s for FP16's kernel ([phase 8 gate](RESULTS.md#phase-8-gate)).
For every token it summed each score across 32 lanes, once per query
head, and every lane redid the online softmax, rescaling its share of
the output.

**Options.**

- Tune the per-token kernel (partials, unpacking). The work per token
  stays.
- Use the matrix units through Metal 4 tensor operations, as prefill does.
  The 4 query heads of a KV head would fill a quarter of a 16-row tile,
  every tile would first be dequantized into threadgroup memory, and the
  inputs would be FP16, which already puts prefill above 1e-3
  ([D7](#d7-prefill-accuracy)), the decode gate.
- Rewrite the SIMD kernel to work a block of 32 tokens at a time: one
  cross-lane sum for all the Key dots of a chunk, one softmax maximum
  per block, and weights shared through threadgroup memory.

**Data** (decode, 5% INT8 pool, 32K; [RESULTS.md](RESULTS.md#after-phase-8-decode-a-block-at-a-time)):

| | FP16 kernel | per-token kernel | block kernel |
|---|---|---|---|
| one layer | 1.107 ms | 0.922 ms | 0.486 ms |
| all 36 layers | 41.7 ms | 44.3 ms | 23.7 ms |
| attention inside the model | 58.2 ms | 60.8 ms | 35.5 ms |
| whole decode step | 90.8 ms | 93.5 ms (0.97×) | 68.2 ms (1.33×) |
| worst decode error against the CPU, attention tests | | 4.5e-7 | 1.7e-6 |

**Decision.** `rkv_attn_map`, the block kernel, decodes when there are 1,
2 or 4 query heads per KV head; Qwen3-4B has 4. The phase 6 kernel stays
as `rkv_attn_map_tok`. It serves 8 query heads per KV head, and
benchmarks select it with a profile ending in `@tok`.

**What follows.**

- Inside the model, a whole decode step is 1.04× faster than with the
  FP16 cache at 4K, 1.33× at 32K and 1.35× at 64K. With the per-token
  kernel it was 0.90–0.98×, in the same rounds. Equal bandwidth would
  allow 2.06× at 32K.
- Both kernels pass the phase 6 decode gate. The block kernel is less
  exact: it sums codes before it subtracts the level offset. Its worst
  error is still about 600 times smaller than the gate.
- The block kernel is still limited by GPU work. Timed alone at 32K, it
  reads its cache at about 61 GB/s, half of FP16's rate; inside the
  model, at about 30 GB/s.
- The 5% INT8 pool of [D14](#d14-default-pool-5-of-tokens-in-int8-rows)
  gains less than the 2.5% FP16 pool (1.33× against 1.43× at 32K). It
  rescues twice as many vectors, and the block kernel corrects each
  rescued vector after its main loop.
- A new test, `decode_group_sizes`, checks 1, 2 and 4 query heads per KV
  head on the block kernel and 8 on the per-token kernel.

## D16. Model files are checked before the GPU sees them

*2026-12-29.*

**Problem.** The parser trusted the file. With the untouched code
([`findings_before.txt`](results/hardening/findings_before.txt)):

- a tensor offset near 2^64, and a shape of [2^33, 2^33], passed the bounds
  check because the sums wrapped; a tensor without dimensions crashed the
  program; an alignment of 0 placed the tensors inside the header;
- a getter returned 0 for a key of another type;
- shapes were never compared with the metadata. Buffers are sized from the
  metadata, but the kernels write as many rows as the tensor has: a file with
  an oversized `attn_q` made `matvec_q4k` write past the end of its buffer.

The same kind of overflow was found twice in llama.cpp's GGUF parser
([CVE-2025-53630](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-vgg9-87g3-85w8),
[CVE-2026-27940](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v)).

**Decision.**

- `gguf.cpp` checks every count, length, type, dimension and offset, and the
  alignment, with overflow-checked arithmetic. Duplicate names are refused.
- `qwen3_config.cpp` requires exactly the tensors of a Qwen3 model, with the
  shapes the metadata implies, before anything is allocated.
- F16 matrices, which the GEMM kernel always supported, are accepted. A head
  grouping the kernels cannot tile, such as the 5 query heads per KV head of
  Qwen3-14B, is refused here and not at the first prefill.

**What followed.** Qwen3-8B, whose `attn_v` matrices are F16, now loads.
Every refusal has a test in the `gguf` group.

## D17. Prompt text cannot become control tokens

*2026-12-29.*

**Problem.** The prompt was pasted into the chat template and encoded in one
piece with control tokens on. A prompt containing `<|im_end|>` and
`<|im_start|>system` opened a system turn. The evaluation tasks encoded their
filler text the same way.

**Decision.** `chat.cpp` writes the control tokens of the template by id.
System and user text are encoded apart from it, with control tokens off.
User-defined tokens such as `<think>` and `<tool_call>` are still
recognized: the reference tokenizer does not treat them as special, and they
open or close no turn. `--raw` keeps the old behaviour, for prompts that
bring their own template.

**What followed.** Token ids of ordinary prompts did not change: the outputs
of the old and the new program are identical
([`outputs_old_vs_new.txt`](results/hardening/outputs_old_vs_new.txt)).

## D18. The tokenizer normalizes to NFC

*2026-12-29.*

**Problem.** Qwen's reference tokenizer applies the Unicode normalization
form C before it splits the text (`Qwen2Converter` and `tokenization_qwen2.py`
in Hugging Face transformers 4.51.3). This tokenizer did not. Ollama does not
either ([`ollama_nfc.txt`](results/hardening/ollama_nfc.txt)), so comparing counts with Ollama ([D8](#d8-tokenizer-check-without-token-ids))
could not show it. Separately, the merge loop was quadratic in the length of
a word, and its cache of words grew without limit.

**Decision.**

- `nfc.cpp` implements NFC with tables generated from macOS
  (`scripts/gen_nfc.swift`). Special tokens are split off first; the
  reference's order of the two steps was not verified.
- The pairs of a word wait in a heap, so a word of n bytes takes O(n log n).
  The word cache is gone.

**Check.**

- Against ICU: 1,102,075 code points and 6,000,000 random sequences, no
  difference ([`nfc_vs_icu.txt`](results/hardening/nfc_vs_icu.txt)).
- On 45 texts in about 40 languages, the token ids are the same as before
  for 43. The Hindi and the Polish text differ, only through NFC
  ([`token_ids_old_vs_new.txt`](results/hardening/token_ids_old_vs_new.txt)).

## D19. Errors are thrown, and memory is counted first

*2026-12-29.*

**Problem.** Library code called `exit()`. A malformed number on the command
line ended in an uncaught exception, `--ctx` was cut to 32 bits without a
word, and nothing compared it with the trained context. The buffers were
allocated and filled before the working-set check, so an oversized `--ctx`
could push the Mac into swap before it was refused.

**Decision.**

- The engine throws `rkv::Error`. Buffers free themselves, so a failed
  construction leaves nothing behind. Only the programs print and exit.
- `cache_config.cpp` computes the size of every cache buffer. The program
  adds weights and activations, and refuses before allocating. A test
  compares the computed sizes with the allocated ones.
- A failed forward leaves the cache marked as half written. It takes no
  further tokens until `reset()` or `restore()`.
- `restore()` takes only a state its own cache saved, and only while the
  tokens it relies on are unchanged. Before, it accepted a state of another
  profile, and one whose sealed blocks had been overwritten.

The one exception: `RESCUEKV_GPU_TIMEOUT` still ends the process with code
75. A command buffer that hangs may go on writing to its buffers, so there is
nothing safe to return to.

## D20. A NaN or an infinity cannot hide in the cache

*2026-12-29.*

**Problem.** A vector holding a NaN was stored as zeros with error 0. It
looked perfect and was never rescued. The sampler did not notice NaN logits
either: with a NaN in first place, greedy decoding returned token 0.

**Decision.**

- The quantizer gives such a vector a NaN scale and an infinite error, on the
  GPU and in the reference. The seal counts it and always sends it to the
  pool, like a sink. If the pool is full, it reads back as NaN.
- The Key mean leaves such vectors out, and the merge step passes a NaN on
  instead of dropping it as an empty partial.
- NaN logits are an error. The program warns, and the evaluation stops, when
  the cache holds vectors that are not finite.

## D21. A seal in three passes

*2026-12-29. Changes the seal of phase 5.*

**Problem.** When a seal wanted more pool rows than were left, the blocks
that claimed first got them. Which ones those were depended on a race between
threadgroups, so the kept vectors were not the worst ones, and the result
changed from run to run. In a test with 3,433 vectors for 1,200 rows, 1 of 12
runs gave identical bytes, and about 1,500 decisions differed from the
largest errors ([`overflow_before.txt`](results/hardening/overflow_before.txt)).

**Options.**

- Sort the errors of the seal on the GPU. More work than needed.
- Find the threshold from the 64-bin histogram. Not exact.
- Give every vector a 16-bit key and find the key where the pool runs out
  with two 256-bin histograms, one per byte. Exact, with ties settled by
  position.

**Decision.** The third. `rkv_seal` scores, `rkv_assign` hands out the rows,
`rkv_rescue` copies them ([ARCHITECTURE.md](ARCHITECTURE.md#append-and-seal-rescuekv_appendmetal)).
Fake quantization uses the same second pass, so both make the same decisions.

**Data** (one layer, median of 60 runs, 5% INT8 pool;
[`seal_before.csv`](results/hardening/seal_before.csv),
[`seal_after.csv`](results/hardening/seal_after.csv)):

| | one kernel | three passes |
|---|---:|---:|
| seal of a 512-token chunk | 0.0361 ms | 0.0439 ms |
| seal of one decode block | 0.0055 ms | 0.0104 ms |
| runs of 12 with identical bytes, pool overflowing | 1 | 12 |
| decisions that differ from the CPU | about 1,500 | 0 |

**What follows.** Over 36 layers the difference is 0.28 ms per 512-token
chunk and 0.18 ms per 32 decoded tokens, against 3,614 ms and 32 × 68.2 ms at
32K. Without an overflow, the outputs are byte for byte those of the old
seal.

## D22. Activations beyond FP16

*2026-12-29.*

**Problem.** The first run of Qwen3-8B gave NaN logits for prompts starting
with "import". The matrix units read activations in FP16, whose largest
number is 65,504. The CPU reference shows 103,221 at the input of `ffn_down`
in layer 2 for that one token. No other token tried exceeds 10,358 on the 8B
and 4,085 on the 4B
([`activation_maxima.txt`](results/hardening/activation_maxima.txt)).

**Options.**

- Clamp to 65,504. Finite, but wrong.
- Scale every row by a constant. It costs precision on every token.
- Scale only the rows that need it, by a power of two. Exact.

**Decision.** The third. `swiglu` finds each token's largest element and
writes 1 or a power of two; `gemm_tensor` applies it on conversion and
divides the output by it.

**Check.** A new test makes the MLP activations of a tiny model 10^4 to
4·10^6 times larger. Without the scale all six cases are infinite; with it
the worst error against the CPU is 2.3e-3, as for normal activations
([`fp16_overflow_before.txt`](results/hardening/fp16_overflow_before.txt),
[`tests.txt`](results/hardening/tests.txt)). The 8B passes the model tests,
and its first greedy token equals Ollama's on all 20 prompts
([`tests_8b.txt`](results/hardening/tests_8b.txt)).

## D23. A portable part, a fuzzer and strict validation

*2026-12-29.*

**Decision.**

- Everything that needs no GPU builds without Metal on any machine:
  the parser, tokenizer, sampler, policy, command line and CPU reference,
  with their tests (`rescuekv_portable_tests`).
- Apple's clang has no libFuzzer. `tests/fuzz.cpp` mutates valid model files
  and texts with a fixed seed, so every case can be replayed. A million of
  each run under AddressSanitizer and UBSan without a report
  ([`fuzz.txt`](results/hardening/fuzz.txt)).

**Finding.** Metal's shader validation reports a fault to the system log and
lets the program go on. A test run under it can pass while a kernel writes
out of bounds: the old program did, with the file of
[D16](#d16-model-files-are-checked-before-the-gpu-sees-them), and exited with
status 0. The runs under the validation layers recorded so far would not have
shown such a fault. Two more variables make a fault visible and fatal
(README, [Test](README.md#test)); the suite passes with them
([`tests_validation.txt`](results/hardening/tests_validation.txt)).
Validation also does not see stores made through tensors. Only `gemm_tensor`
makes them, so its test now surrounds the output with guard values.

## D24. Result files are never overwritten or mixed

*2026-12-29.*

**Problem.** The programs overwrote an existing CSV, and `reproduce.sh`
deleted some. An interrupted evaluation resumed by profile name alone, so
another text, seed or model silently reused old rows. Twenty files in
`results/` contain the path of a home folder.

**Decision.**

- A results file is created, never overwritten. `ppl` and `tasks` may
  continue a file only if its key is the same: model, text and program by
  SHA-256, and every setting.
- Files are recorded by name, size and SHA-256, without their folder. The old
  files stay as they are.
- `reproduce.sh` writes every run to a new folder.
