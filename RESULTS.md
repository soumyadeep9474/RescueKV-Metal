# Results

Every number here was measured on one machine with one model, and comes
from the files in [`results/`](results/). The design behind the numbers is
in [ARCHITECTURE.md](ARCHITECTURE.md), and the choices that shaped them are
in [DECISIONS.md](DECISIONS.md).

**Status (2026-12-29).** Phases 0 to 8 are done. Phase 7 passed with
one miss, which is documented: 32K multi-hop tracing. In phase 8 the fused
decode kernel is faster than FP16's when timed alone, but not inside the
model. The reason is documented with GPU timings
([phase 8 gate](#phase-8-gate)). After phase 8 the default pool became
5% of tokens in INT8 rows ([D14](DECISIONS.md#d14-default-pool-5-of-tokens-in-int8-rows)),
and a new decode kernel, which works a block of 32 tokens at a time, made
a whole 32K decode step 1.33× faster than with the FP16 cache
([after phase 8](#after-phase-8-decode-a-block-at-a-time)). A review for
correctness and security followed ([hardening](#hardening)). It fixed the
defects listed there and left every published quality figure as it was.

## Contents

- [Setup](#setup)
- [Summary](#summary)
- [Phase gates](#phase-gates)
- [Cache size](#cache-size)
- [Phase 4: choosing the profile](#phase-4-choosing-the-profile)
- [Phase 7: long-context tasks](#phase-7-long-context-tasks)
- [Phase 7: perplexity, agreement and ablations](#phase-7-perplexity-agreement-and-ablations)
- [Phase 8: speed](#phase-8-speed)
- [After phase 8: decode a block at a time](#after-phase-8-decode-a-block-at-a-time)
- [Hardening](#hardening)
- [Measurement conditions](#measurement-conditions)
- [Raw files](#raw-files)

## Setup

| Item | Value |
|---|---|
| Machine | Apple M5 MacBook Air (Mac17,3): 10-core GPU, 24 GB unified memory, fanless; macOS 27.0; on mains power |
| GPU limits reported by Metal | `recommendedMaxWorkingSetSize` 19.07 GB, `maxBufferLength` 14.30 GB |
| Model | Qwen3-4B-Instruct-2507, Q4_K_M (Ollama tag `qwen3:4b-instruct-2507-q4_K_M`, blob `sha256-85e4a5b7…b18b9`): 36 layers, 32 query heads, 8 KV heads, head size 128, trained context 262,144 |
| Text | `MANWIDTH=80 man zshall \| col -b`, SHA-256 `e7f50da3156d389bc07febd72a80aa6c488473c7b41a4f0a66a71cf434addd7d` |
| Baseline | the FP16 cache of the same engine, on the same inputs |
| Profiles measured | K3/V3, rotation, L2 rescue and centered Keys, with two pools. Results without a pool named are for 2.5% of tokens in FP16 rows (`k3-v3-rot-l2-2.5-ctrk`), the default when they were measured. The default since [D14](DECISIONS.md#d14-default-pool-5-of-tokens-in-int8-rows) is 5% of tokens in INT8 rows (`k3-v3-rot-l2-5-int8-ctrk`), measured for size, perplexity and speed, not on the long-context tasks |
| Build | Release, Metal shading language 4.1, metal-cpp 27.0.1, no warnings |

## Summary

Unless a pool is named, results are for the 2.5% FP16 pool, the default
when they were measured.

- **Size.** At a 32K context the cache takes 1,080 MB instead of
  4,832 MB, 4.47× smaller. The design formula gives 3.54 bits per stored
  element (4.52×).
- **Retrieval.** Within 3 points of FP16 in 3 of 4 cells. In the fourth,
  multi-hop tracing at 32K, it scored 6 points lower (90% against 96%),
  which misses the target. That is 4 samples lost and 1 gained out of 50.
- **Perplexity.** On the real packed cache, the chosen profile is 0.34%
  above FP16 on 32,767 tokens of text, within the 1% target. Top-1
  agreement with FP16 is 95.4%, and the mean KL divergence is 0.018 nats.
- **Rescue rule.** At the same 2.5% budget, error-triggered (L2) rescue
  beat random rescue (+0.34% against +0.76%) and the small-norm rule of OTT
  (+0.90%). Without rescue, the profile is 2.68% above FP16.
- **Rescue.** Overflow was 0 in every reported run. The cache rescued
  2.31% of Keys and 2.22% of Values. One timing run, on caches filled with
  synthetic data, did overflow and was discarded
  ([D13](DECISIONS.md#d13-whole-model-timings-on-real-text)).
- **3-bit Keys on this model.** They break it without Key centering:
  perplexity rises 21.4% even with rotation and rescue. With centered Keys,
  3 bits work.
- **The default pool since [D14](DECISIONS.md#d14-default-pool-5-of-tokens-in-int8-rows).** A 5% pool of INT8 rows takes the
  same memory as the 2.5% FP16 pool (4.47× against 4.48× smaller than
  FP16). It scores better: +0.09% against +0.34% perplexity, with a lower
  mean KL. With the block decode kernel its decode steps take 1–7% longer
  (up to 3% with phase 8's kernel). It has not been run through the
  long-context tasks.
- **Safer Keys.** 4-bit Keys (K4/V3, 2% pool, centered) cut the mean KL to
  a third of the 2.5% FP16 pool's, at 4.01× smaller instead of 4.48×.
- **Speed.** With the decode kernel written after phase 8, RescueKV makes
  decoding faster on this machine; prefill stays slower. These timings are
  for the 5% INT8 pool.
  - Timed alone at 32K, the block decode kernel is 2.28× faster than
    FP16's in one layer, and 1.76× over all 36 layers.
  - Inside the model, a whole decode step is 1.04× faster than with the
    FP16 cache at 4K, 1.33× at 32K and 1.35× at 64K. Equal bandwidth
    would allow 1.18–2.64×.
  - The kernel is still limited by GPU work: inside the model it reads its
    cache at about 30 GB/s, against 83–115 GB/s for FP16.
  - In phase 8 the per-token kernel was 1.31× faster than FP16's alone
    (2.5% FP16 pool), but a whole decode step ran at 0.94–1.02× FP16's
    speed.
  - A 512-token prefill chunk takes 4–13% longer.
  - Ollama's q4_0 cache decodes 1.32× faster than its own f16 cache at
    32K on the same machine.

## Phase gates

The gates come from the original design (section 8). A gate is never
loosened. A miss is written down here instead.

| Phase | Gate | Measured | Result |
|---|---|---|---|
| 0. Preflight | all items present; the GGUF opens; its architecture is qwen3 | all present; architecture qwen3 | passed |
| 1. CPU reference | 100,000 random vectors round-trip exactly; un-rotate(rotate(x)) error < 1e-5; Gaussian error ≈ 0.19 | 0 mismatches at 3, 4 and 8 bits; 3.3e-7; 0.190 with the Value scale, 0.193 with the Key scale | passed |
| 2. Metal base | FP16 map and merge kernels within 1e-3 relative L2 of the CPU for N = 1, 31, 32, 33, 4095, 4096, 65536 | worst 1.6e-6 (N = 65,536); 7.8e-6 with a single partition at N = 4096 | passed |
| 3. Qwen3 on FP16 | token ids match Ollama on 50 strings; the first greedy token matches on at least 19 of 20 prompts | token counts match on 50 of 50 strings, at all 1,622 character-boundary prefixes; 20 of 20 tokens match, largest log-probability difference 0.041 | passed; the count check replaces an id check, see [D8](DECISIONS.md#d8-tokenizer-check-without-token-ids) |
| 4. Probe | a written choice of profile, backed by a table | [table below](#phase-4-choosing-the-profile). The rule picks K8/V3 (2.65×); K3/V3 with centered Keys was chosen instead | passed, see [D2](DECISIONS.md#d2-profile-k3v3-with-key-centering) |
| 5. Append and seal | ≥ 99.9% of codes equal the CPU; every rescued row found at its slot; no out-of-bounds write under forced overflow; 50 runs give identical looked-up contents | 100% of codes equal overall (lowest configuration 99.9996%); 0 rescued elements differ; guard bytes intact; 50 of 50 runs identical | passed |
| 6. Fused attention | within 1e-3 of the CPU reference on the same cache; with 100% rescue, within 1e-3 of the FP16 kernel | **decode:** worst 4.5e-7 against the CPU (1.7e-6 with the block kernel written after phase 8), worst 4.5e-4 against the FP16 kernel. **prefill:** 5.3–5.8e-4 against the CPU for the chosen profile, but up to 1.14e-3 without rotation; 1.50e-3 against the FP16 kernel with 100% rescue | decode passed; prefill misses, documented in [D7](DECISIONS.md#d7-prefill-accuracy) |
| 7. Quality | the targets of section 9 met, or the miss documented | perplexity +0.34% (limit +1%); retrieval within 3 points in 3 of 4 cells, with 32K multi-hop at −6 points, documented below; all ablations A0–A9 run; all 30 tests clean under Metal's validation layers; overflow 0 everywhere | passed, one miss documented |
| 8. Speed | the fused kernel faster than the FP16 kernel at 32K, or the reason documented with GPU timings | one layer: 0.855 against 1.119 ms (1.31×); all 36 layers: 43.6 against 44.3 ms (1.02×); inside the model: 51.5 against 48.8 ms of attention (0.95×), and 0.97× for the whole decode step. After phase 8, the block kernel with the 5% INT8 pool: one layer 0.486 against 1.107 ms (2.28×); all 36 layers 23.7 against 41.7 ms (1.76×); inside the model 35.5 against 58.2 ms of attention (1.64×), and 1.33× for the whole decode step | passed for the kernel alone; not faster inside the model, with the reason documented ([phase 8 gate](#phase-8-gate)); faster inside the model since the block kernel ([after phase 8](#after-phase-8-decode-a-block-at-a-time)) |

The design places prefill in phase 8. It was built early, on the GPU's
matrix units, and feeds them FP16 inputs. The FP16 baseline's own prefill
kernel is 0.78–1.49e-3 away from the float reference for the same reason.
All 31 tests pass ([`results/tests.txt`](results/tests.txt)). For prefill,
the tests allow 3e-3 rather than the gate's 1e-3. Prefill keeps its FP16
inputs, and the miss stays documented (D7).

Other checks from the same test run:

| Check | Result |
|---|---|
| whole forward pass, logits against the CPU model | 3.7e-4 relative L2 (prefill path), 3.8e-5 (decode path); the same argmax token |
| decode attention at N = 65,536 against the CPU | 1.3e-6 (7.0e-7 with the per-token kernel of phase 6); 2.25% of Keys and Values rescued |
| snapshot restore | bit-identical to the first pass and to a fresh cache |
| seal, 512 tokens × 8 heads × K and V | 0.130 ms median GPU time (8 simdgroups × 4 tokens), 0.075 ms (32 × 1); over four runs of the test without validation layers, 0.090–0.130 ms and 0.031–0.075 ms |
| INT8 pool rows against the FP16 rows | 0.50% (Keys) and 0.65% (Values) mean relative error |

## Cache size

This is the allocated bytes of every cache buffer (`allocatedSize()`),
for a cache built as the command-line program builds it, with prefill
chunks of up to 512 tokens ([`results/sizes.csv`](results/sizes.csv)). All
profiles here use centered Keys:

| Profile | 16K | 32K | 64K | Smaller than FP16 by, at 16K / 32K / 64K |
|---|---|---|---|---|
| FP16 | 2,415.9 MB | 4,831.8 MB | 9,663.7 MB | 1 |
| K3/V3, 2.5% FP16 pool (the default until D14) | 545.6 MB | 1,080.2 MB | 2,149.4 MB | 4.43× / 4.47× / 4.50× |
| **K3/V3, 5% INT8 pool (default)** | **546.5 MB** | **1,082.1 MB** | **2,153.2 MB** | **4.42× / 4.47× / 4.49×** |
| K3/V3, 5% FP16 pool | 605.8 MB | 1,200.9 MB | 2,390.9 MB | 3.99× / 4.02× / 4.04× |
| K3/V3, 10% FP16 pool | 726.4 MB | 1,442.2 MB | 2,873.9 MB | 3.33× / 3.35× / 3.36× |
| K4/V3, 2% FP16 pool | 608.9 MB | 1,206.9 MB | 2,403.0 MB | 3.97× / 4.00× / 4.02× |

The task runs allocated the same bytes: 545.6 MB at 16K and 1,080.2 MB at
32K for the 2.5% FP16 pool.

From the design formula, averaged over K and V:

| Profile | Bits per element | Smaller than FP16 by |
|---|---|---|
| K8/V3, 2.5% FP16 pool | 6.04 | 2.65× |
| K4/V3, 2.5% FP16 pool | 4.04 | 3.96× |
| K3/V3, 2.5% FP16 pool | 3.54 | 4.52× |
| K3/V3, 5% INT8 pool | 3.55 | 4.51× |

The formula leaves out the fixed hot window, the prefill scratch,
alignment and the Key means (144 KiB). These parts do not grow with the
context, so the allocated ratio approaches the formula as the context
grows: 4.43× at 16K, 4.47× at 32K and 4.50× at 64K, against 4.52×.

## Phase 4: choosing the profile

Method: one context of 32,768 tokens, prefilled in 32-token chunks, with
all 32,767 next tokens scored. Every block of 32 tokens that leaves the hot
window is quantized and reconstructed inside the FP16 cache unless it is
rescued (fake quantization). The newest 32–63 tokens stay exact. Rescue
covers the 32 sinks always, plus the L2 trigger with a per-layer,
per-stream τ, paced to 90% of a pool of 2.5%. Pool overflow was 0 in every
row. Target: at most 1% higher perplexity than FP16.

The design's rule takes the first profile that passes:

| Profile | Perplexity | Change from FP16 | Top-1 agreement | Mean \|ΔNLL\| | Passes |
|---|---|---|---|---|---|
| FP16 | 6.6551 | | | | |
| 1. K3/V3, no rotation, L2 2.5% | 3421.0 | +51,304% | 4.62% | 6.363 | no |
| 2. K3/V3, rotation, L2 2.5% | 8.0907 | +21.57% | 83.16% | 0.478 | no |
| 3. K4/V3, rotation, L2 2.5% | 6.8072 | +2.29% | 91.87% | 0.208 | no |
| 4. K8/V3, rotation, L2 2.5% | 6.6382 | −0.25% | 98.21% | 0.040 | yes: the rule's choice |

Diagnostics on the same text. Key centering, which the design did not
include, subtracts a per-head mean from every Key and adds it back in
attention:

| Profile | Perplexity | Change from FP16 | Top-1 agreement | Mean \|ΔNLL\| |
|---|---|---|---|---|
| K4/V3, rotation, no rescue | 6.8052 | +2.26% | 91.49% | 0.219 |
| K4/V3, rotation, L2 5% | 6.8104 | +2.33% | 91.79% | 0.209 |
| K4/V3, Lloyd-Max Keys, rotation, L2 2.5% | 6.7250 | +1.05% | 93.29% | 0.171 |
| **K3/V3, rotation, L2 2.5%, centered Keys** | **6.6653** | **+0.15%** | **95.26%** | **0.117** |
| K3/V3, rotation, no rescue, centered Keys | 6.8434 | +2.83% | 92.78% | 0.183 |
| K3/V3, Lloyd-Max Keys, L2 2.5%, centered Keys | 6.6724 | +0.26% | 95.59% | 0.113 |
| K4/V3, rotation, L2 2.5%, centered Keys | 6.6516 | −0.05% | 97.28% | 0.064 |
| K4/V3, rotation, no rescue, centered Keys | 6.6706 | +0.23% | 95.76% | 0.101 |

What the dump of one 8,192-token context shows (means over 36 layers,
[`results/probe_stats.txt`](results/probe_stats.txt)):

| Statistic | Keys | Values |
|---|---|---|
| share of energy in the top 4 coordinates | 0.54 (0.99 in layer 0) | 0.25 |
| the same after rotation | 0.17 | 0.19 |
| share of a head's energy in its top 4 channels | 0.46 | 0.13 |
| vector norm p1 / p50 / p99 | 21.9 / 30.4 / 40.4 | 5.3 / 10.1 / 20.8 |
| 3-bit relative error, no rotation | uniform 0.53, Lloyd-Max 0.49, affine 0.37 | uniform 0.23 |
| 3-bit relative error, rotation | uniform 0.18, Lloyd-Max 0.18, affine 0.20 | uniform 0.19 |
| 4-bit / 8-bit relative error, rotation | 0.101 / 0.0089 | 0.104 / 0.0089 |
| change in attention output at 3 bits, rotation | K only 0.345, V only 0.123, both 0.374 | |
| the same without rotation | K only 1.710, V only 0.237, both 1.664 | |

Reading:

- 3-bit Keys break this model, even with rotation and rescue (+21.6%).
  Values tolerate 3 bits.
- Keys share a large per-head component: 46% of a head's energy sits in 4
  fixed channels. A per-vector scale spends its few levels on that shared
  part. Subtracting a per-head mean first is what makes 3-bit and 4-bit
  Keys work.
- Without centering, L2 rescue adds nothing measurable at 4 bits: +2.26%
  with no rescue, +2.29% at 2.5%, +2.33% at 5%. With centered 3-bit Keys it
  decides the result: +2.83% with no rescue, +0.15% with 2.5%. The real
  cache confirms this in
  [phase 7](#phase-7-perplexity-agreement-and-ablations): +2.68% and
  +0.34%.

## Phase 7: long-context tasks

Method (`rescuekv_eval tasks`):

- **Document.** Each sample is a document of consecutive lines of the
  zshall text that fills the context, with facts inserted between lines at
  random depths. The generators are written in C++ with fixed seeds.
- **Multi-hop.** One chain of variable assignments in RULER's
  variable-tracking form (`VAR A = 12345`, `VAR B = VAR A`, and so on), four
  hops long, so five variables. The question asks for every variable
  assigned the chain's number. An answer counts as right when it names all
  five, in any order (RULER's `string_match_all`).
- **Multi-needle.** Four key–value "special magic numbers"; the question
  asks for one of them. An answer counts as right when its first number is
  that key's.
- **Procedure.** Each cache prefills the document once. The two questions
  then follow it through `save()`/`restore()`, in RULER's wording. Decoding
  is greedy, with thinking turned off (`/no_think`).
- **Pairing.** 50 paired samples per cell: FP16 and RescueKV see the same
  documents and questions.

| Context | Task | FP16 | RescueKV | Change (points) | Lost / gained | McNemar exact p | Within 3 points |
|---|---|---|---|---|---|---|---|
| 16K | multi-hop | 100% | 100% | 0 | 0 / 0 | 1.000 | yes |
| 16K | multi-needle | 100% | 100% | 0 | 0 / 0 | 1.000 | yes |
| 32K | multi-hop | 96% | 90% | −6 | 4 / 1 | 0.375 | **no** |
| 32K | multi-needle | 100% | 100% | 0 | 0 / 0 | 1.000 | yes |

"Lost" means FP16 was right and RescueKV wrong; "gained" is the reverse.

The 32K multi-hop cell misses the target by 3 points:

- RescueKV lost samples 0, 5, 42 and 48, and gained sample 47. Both caches
  failed sample 9.
- Every wrong answer, from either cache, has the same form: one variable is
  named twice, and one variable of the chain is missing (two in sample
  48).
- With 5 discordant pairs out of 50, the difference is not statistically
  significant (p = 0.375). The target is a point difference, though, so
  this counts as a miss.
- A rerun with more samples was considered and not done
  ([D9](DECISIONS.md#d9-the-32k-multi-hop-miss-is-documented-not-rerun)).

Across the 200 RescueKV runs, overflow was 0, and 2.31% of Keys and 2.22%
of Values were rescued.

## Phase 7: perplexity, agreement and ablations

Method (`rescuekv_eval ppl`):

- The first 32,768 tokens of the text form one context. It runs in chunks
  of 32 tokens, and every token after the first is scored: 32,767 tokens.
- The FP16 cache and up to five RescueKV caches run in lockstep, so KL
  divergence and top-1 agreement compare full next-token distributions.
- These are the real packed caches at a capacity of 32,768 tokens, not
  fake quantization.

Overflow was 0 in every row.

### Ablations A0 to A6

As the design specifies:

| ID | K/V bits, rotation, rescue | Perplexity | Change from FP16 | Top-1 agreement | Mean KL | p99 KL | Rescued K / V | Smaller than FP16 by |
|---|---|---|---|---|---|---|---|---|
| A0 | FP16 | 6.6551 | | | | | | 1.00× |
| A1 | 3/3, no rotation, none | 4799.97 | +72,025% | 4.41% | 6.964 | 18.10 | 0 / 0 | 5.05× |
| A2 | 3/3, no rotation, L2 2.5% | 4004.71 | +60,075% | 4.41% | 6.803 | 17.25 | 2.25% / 2.25% | 4.48× |
| A3 | 3/3, rotation, none | 8.1593 | +22.60% | 82.01% | 0.285 | 3.870 | 0 / 0 | 5.05× |
| A4 | 3/3, rotation, L2 2.5% | 8.0784 | +21.39% | 83.13% | 0.260 | 3.652 | 2.25% / 2.25% | 4.48× |
| A5 | 3/3, rotation, small norm 2.5% | 8.1519 | +22.49% | 82.71% | 0.271 | 3.752 | 2.13% / 2.13% | 4.48× |
| A6 | 3/3, rotation, random 2.5% | 8.1361 | +22.25% | 82.69% | 0.269 | 3.622 | 2.25% / 2.25% | 4.48× |

The same ablations with centered Keys (K3/V3, rotation):

| ID | Rescue | Perplexity | Change from FP16 | Top-1 agreement | Mean KL | p99 KL | Rescued K / V | Smaller than FP16 by |
|---|---|---|---|---|---|---|---|---|
| A3, centered | none | 6.8334 | +2.68% | 92.83% | 0.0375 | 0.344 | 0 / 0 | 5.05× |
| **A4, centered (default until D14)** | **L2 2.5%** | **6.6780** | **+0.34%** | **95.36%** | **0.0181** | **0.163** | 2.25% / 2.25% | 4.48× |
| A5, centered | small norm 2.5% | 6.7152 | +0.90% | 95.05% | 0.0213 | 0.190 | 2.13% / 2.13% | 4.48× |
| A6, centered | random 2.5% | 6.7060 | +0.76% | 94.73% | 0.0228 | 0.200 | 2.25% / 2.25% | 4.48× |

Notes on the columns:

- KL is KL(FP16 ‖ RescueKV), in nats, over the full vocabulary.
- "Smaller than FP16 by" uses the allocated cache. These runs use
  32-token chunks, so their prefill scratch is smaller than in the task
  runs, which gives 4.48× here against 4.47× there.

Reading:

- **Rotation is required.** Without it, 3-bit Keys and Values destroy the
  model (A1), and rescue does not help (A2).
- **Rotation alone is not enough for 3-bit Keys on this model.** It gives
  +22.6% (A3). Adding rescue barely helps: +21.4% (A4).
- **With centered Keys, rescue decides the result.** The profile is +2.68%
  without rescue and +0.34% with L2 rescue.
- **Choosing tokens by their error matters, but modestly.**
  - The design asks whether A4 beats A3 and A6. It does, in both variants,
    so error-triggered rescue did add something on this model.
  - With centered Keys, L2 rescue gives +0.34% against +0.76% for random
    rescue at the same budget. Its mean KL is 21% lower, and its top-1
    agreement 0.6 points higher.
  - Random rescue already recovers most of the gap between no rescue and
    L2 rescue.
  - Every rescue configuration also keeps the 32 sink tokens in FP16, and
    the configurations without rescue do not. So part of the step from A3
    to A6 comes from the sinks.
- **The small-norm rule of OTT is the weakest rule here.** It does worse
  than random rescue in both variants.
- **The phase 4 probe was optimistic.** Its fake quantization predicted
  +0.15% for A4; the real cache gives +0.34%.

L2 is the best rule, so A7 to A9 use it.

### By position (2.5% FP16 pool)

| Tokens | FP16 perplexity | RescueKV perplexity | Change | Mean KL | Top-1 agreement |
|---|---|---|---|---|---|
| 1–4,096 | 6.8419 | 6.8218 | −0.29% | 0.0154 | 96.48% |
| 4,097–8,192 | 6.3412 | 6.3396 | −0.03% | 0.0131 | 95.56% |
| 8,193–12,288 | 7.5882 | 7.6233 | +0.46% | 0.0166 | 95.41% |
| 12,289–16,384 | 6.2546 | 6.3176 | +1.01% | 0.0164 | 95.17% |
| 16,385–20,480 | 7.4406 | 7.4198 | −0.28% | 0.0254 | 94.92% |
| 20,481–24,576 | 4.6567 | 4.6774 | +0.44% | 0.0159 | 95.80% |
| 24,577–28,672 | 7.0466 | 7.1097 | +0.90% | 0.0201 | 95.14% |
| 28,673–32,767 | 7.6540 | 7.6963 | +0.55% | 0.0215 | 94.36% |

The perplexity change per range moves between −0.3% and +1.0%, with no
clear trend. Mean KL and top-1 agreement drift slowly worse as the context
grows. From the first 4K tokens to the last, KL goes from 0.015 to 0.022,
and top-1 agreement from 96.5% to 94.4%.

### Ablations A7 to A9

These use L2 rescue, the best rule, with rotation. Each answers one
question of the design:

- **A7:** what do safer Keys cost?
- **A8:** what does a bigger pool buy?
- **A9:** can 5% rescue and 4.5× coexist?

As the design specifies:

| ID | K/V bits, rescue | Perplexity | Change from FP16 | Top-1 agreement | Mean KL | p99 KL | Rescued K / V | Smaller than FP16 by |
|---|---|---|---|---|---|---|---|---|
| A7 | 4/3, L2 2% | 6.8060 | +2.27% | 91.88% | 0.0549 | 0.610 | 1.80% / 1.80% | 4.01× |
| A8 | 3/3, L2 5% | 7.9569 | +19.56% | 83.90% | 0.2416 | 3.415 | 4.50% / 4.49% | 4.03× |
| A8 | 3/3, L2 10% | 7.7714 | +16.77% | 84.73% | 0.2190 | 3.238 | 9.00% / 8.99% | 3.35× |
| A9 | 3/3, L2 5%, INT8 pool | 7.9444 | +19.37% | 83.88% | 0.2434 | 3.396 | 4.50% / 4.49% | 4.47× |

With centered Keys, with A4 (the 2.5% FP16 pool) for reference:

| ID | K/V bits, rescue | Perplexity | Change from FP16 | Top-1 agreement | Mean KL | p99 KL | Rescued K / V | Smaller than FP16 by |
|---|---|---|---|---|---|---|---|---|
| A4, centered (default until D14) | 3/3, L2 2.5% | 6.6780 | +0.34% | 95.36% | 0.0181 | 0.163 | 2.25% / 2.25% | 4.48× |
| A7, centered | 4/3, L2 2% | 6.6513 | −0.06% | 97.12% | 0.0065 | 0.049 | 1.80% / 1.80% | 4.01× |
| A8, centered | 3/3, L2 5% | 6.6550 | −0.00% | 95.44% | 0.0171 | 0.146 | 4.50% / 4.50% | 4.03× |
| A8, centered | 3/3, L2 10% | 6.6541 | −0.02% | 95.54% | 0.0162 | 0.126 | 9.00% / 9.00% | 3.35× |
| **A9, centered (default since D14)** | **3/3, L2 5%, INT8 pool** | **6.6613** | **+0.09%** | **95.56%** | **0.0172** | **0.146** | 4.50% / 4.50% | **4.47×** |

Reading:

- **Below-FP16 perplexities are noise.** Changes from −0.06% to −0.00%
  sit within noise of FP16, and the KL divergence shows that these caches
  still differ from it.
- **Without centering, nothing passes.** Not 4-bit Keys (+2.27%), and not
  a pool four times larger (+16.8% at 10%).
- **A7: safer Keys cost 12% more memory.** With centered Keys, 4-bit Keys
  cut the mean KL to about a third of A4's (0.0065 against
  0.0181) and raise top-1 agreement to 97.1%. The cost is the size: 4.01×
  smaller than FP16 instead of 4.48×.
- **A8: a bigger pool buys little.** With centered Keys, mean KL drops 6%
  at 5% (11% more memory) and 10% at 10% (34% more memory).
- **A9: yes, 5% rescue and 4.5× coexist.** With centered Keys, a 5% pool
  of INT8 rows takes the same memory as A4's 2.5% FP16 pool (4.47×
  against 4.48×). It is better on every measure: +0.09% against +0.34%
  perplexity, mean KL 0.0172 against 0.0181, and top-1 agreement 95.56%
  against 95.36%. INT8 rows cost almost nothing in quality: the 5% INT8
  pool's mean KL is within 1% of the 5% FP16 pool's.

The phase 8 timings include this INT8 profile. Its decode steps take up
to 3% longer than A4's, and its prefill is as fast
([whole model steps](#whole-model-steps)). It became the default after
phase 8 ([D14](DECISIONS.md#d14-default-pool-5-of-tokens-in-int8-rows)).
With the block decode kernel written after phase 8, its decode steps take
1–7% longer than A4's
([after phase 8](#after-phase-8-decode-a-block-at-a-time)).

### Validation layers

The tests ran under Metal's validation layers (`MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1`) on 2026-12-27, at the end of phase 7 (30 tests)
and again with the block decode kernel (31 tests), and all passed. The
output has no validation message: the only lines outside the test output
are Metal's two banners confirming that API and GPU validation were on
([`results/tests_validation.txt`](results/tests_validation.txt)).

These two runs prove less than they seem to: Metal reports a shader fault to
the system log and lets the program go on, so a fault would not have shown
([D23](DECISIONS.md#d23-a-portable-part-a-fuzzer-and-strict-validation)). The
run of 2026-12-29, with faults made fatal, does show them, and passes
([hardening](#hardening)).

## Phase 8: speed

In this section "RescueKV" is the 2.5% FP16 pool, the default when the
timings were taken. The 5% INT8 pool, the default since D14, has its own
columns.

Phase 8 timed the per-token decode kernel of phase 6, kept as
`rkv_attn_map_tok`. The block kernel that replaced it is timed in
[After phase 8](#after-phase-8-decode-a-block-at-a-time).

Conditions:

- Times come from `GPUStartTime` and `GPUEndTime`, not wall clock.
- Each figure is the median of 20 runs, after 3 warm-up rounds were
  dropped.
- The configurations took turns in an order that rotated every round, so
  that they all ran under the same changing conditions.
- The Mac was on mains power, fully awake, with the display on
  (`caffeinate -d -i -s`).
- macOS reported the thermal state as "fair", the second of its four
  levels, throughout. The machine was warm from two hours of evaluation
  before the timings began.
- The runs followed one another: the one-layer attention test (15:51 to
  15:53), the 36-layer test (16:33 to 17:01) and its 16K rerun (17:01 to
  17:03), the whole-model timings (17:04 to 17:58), then Ollama (17:59 to
  18:45).

### Attention kernels alone

From `rescuekv_kernels attn`. The test drives one layer of 32 query heads
and 8 KV heads with synthetic activations. A forward of a chunk includes
the append, the attention and, for RescueKV, the seal when one is due.

**Decode, one token, one layer:**

| Context | FP16 ms | RescueKV ms | Speedup | MB read, FP16 / RescueKV | GB/s, FP16 / RescueKV | 5% INT8 pool ms |
|---|---|---|---|---|---|---|
| 4K | 0.161 | 0.129 | 1.25× | 16.8 / 3.8 | 104 / 29 | 0.137 |
| 8K | 0.296 | 0.225 | 1.31× | 33.6 / 7.5 | 113 / 33 | 0.241 |
| 16K | 0.566 | 0.420 | 1.35× | 67.1 / 14.8 | 119 / 35 | 0.434 |
| **32K** | **1.119** | **0.855** | **1.31×** | 134.2 / 29.5 | 120 / 35 | 0.826 |
| 64K | 2.212 | 1.669 | 1.33× | 268.4 / 58.8 | 121 / 35 | 1.833 |

**Decode, one token, all 36 layers.** The same test with 36 layers in one
command buffer (`--layers 36`), so that each run reads every layer's
cache, as a decode step of the model does. The last column divides the time
per layer by the one-layer time above.

| Context | FP16 ms | RescueKV ms | Speedup | GB/s, FP16 / RescueKV | 5% INT8 pool ms | Per layer vs one layer, FP16 / RescueKV |
|---|---|---|---|---|---|---|
| 16K | 20.11 | 14.87 | 1.35× | 120 / 36 | 15.35 | 0.99 / 0.98 |
| **32K** | **44.33** | **43.56** | **1.02×** | 109 / 24 | 45.69 | 1.10 / 1.42 |
| 64K | 89.11 | 89.45 | 1.00× | 108 / 24 | 94.17 | 1.12 / 1.49 |
| 16K, run again after the 64K part | 20.83 | 18.66 | 1.12× | 116 / 29 | | 1.02 / 1.23 |

At 32K and 64K the 10th–90th percentile ranges of FP16 and RescueKV
overlap almost entirely (32K: 41.7–49.9 ms and 39.7–50.8 ms).

**Prefill attention.** The table gives RescueKV's time as a multiple of
FP16's, so a value above 1 means slower:

| Context | 32-token chunk, FP16 ms | 32-token chunk, RescueKV / FP16 | 512-token chunk, FP16 ms | 512-token chunk, RescueKV / FP16 |
|---|---|---|---|---|
| 4K | 0.515 | 1.20 | 6.07 | 1.17 |
| 8K | 0.873 | 1.22 | 11.01 | 1.24 |
| 16K | 1.650 | 1.23 | 21.36 | 1.29 |
| 32K | 3.193 | 1.24 | 42.41 | 1.30 |
| 64K | 6.257 | 1.27 | 102.41 | 1.32 |

**Seal**, timed alone in its own command buffer, for one layer, 8 KV
heads, K and V:

| Context | 512-token chunk (16 blocks per head) | decode step that completes a block |
|---|---|---|
| 4K to 32K | 0.033–0.035 ms | 0.005–0.006 ms |
| 64K | 0.047–0.049 ms | 0.008–0.010 ms |

Over 36 layers, the seal of a 512-token chunk takes 1.38 ms at 16K and
1.73–1.74 ms at 32K and 64K.

Reading:

- **In one layer, the fused kernel is faster.** At 32K it takes 0.855 ms,
  against 1.119 ms for the FP16 kernel: 1.31× faster. It is 1.25–1.35×
  faster at every length.
- **Over all 36 layers it is not, at 32K and 64K.** The two caches take
  the same time there. At 16K the 36-layer run keeps the one-layer
  speedup, 1.35×.
- **RescueKV's kernel loses speed when the GPU has been busy for a long
  time; FP16's barely does.**
  - At 32K and 64K, RescueKV's time per layer is 1.42–1.49× its one-layer
    time. FP16's is 1.10–1.12×.
  - The 16K case, run again right after the 64K part, took 25% longer
    for RescueKV and 4% longer for FP16. The test and its data were the
    same.
  - The one-layer runs last about 1 ms each, the 36-layer runs 15 to 95
    ms. The Mac is fanless.
  - GPU clocks cannot be read without administrator rights, so they were
    not recorded. The [whole-model timings](#whole-model-steps) include a
    fixed reference workload that shows how GPU speed changed during that
    run.
- **Decode is not limited by memory bandwidth.**
  - RescueKV reads 4.4–4.6× fewer bytes than FP16, but even in one layer
    it runs only about 1.3× faster.
  - FP16 reaches 104–121 GB/s, up to 79% of the M5's 153 GB/s. RescueKV
    reaches about 35 GB/s in one layer, and 24 GB/s over 36 layers at
    32K and 64K.
  - The time goes to the work done per token (unpacking codes, reading the
    directory, applying the scale), or to too little parallelism. A
    profiler would have to tell which. Work done on the GPU slows down
    when the GPU does, which would explain why RescueKV is the one that
    loses speed.
  - A kernel that read its bytes at FP16's rate would be about 4.5× faster
    than FP16. That is the room left for tuning.
- **Prefill attention takes 1.17–1.32 times as long as FP16's.** It runs
  on the matrix units, and RescueKV first dequantizes every tile into
  threadgroup memory.
- **Pool size and format change the speed a little.** The 5% INT8 pool
  takes from 3% less to 10% more time than the 2.5% FP16 pool in one layer, and
  3–5% more over 36 layers.
- **The seal is cheap.** For a 512-token chunk it takes 0.034 ms per
  layer, less than 0.1% of that layer's prefill attention at 32K.

### Whole model steps

From `rescuekv_kernels e2e`.

- Each cache was filled by running the model on the first `ctx` tokens of
  the zsh manual, in 512-token chunks. A decode step, and a 512-token
  prefill chunk continuing the text, were then timed. Both run all 36
  layers and the logits of the last token.
- A 64-token FP16 cache was timed in the same rounds as a reference. It
  does all the work of a step except attention over a long context.
  Subtracting its time from a step's gives that step's attention inside
  the model.
- Overflow was 0 in every row, after both kinds of step.

**Decode, one token.** The ceiling is the speedup that reading fewer bytes
at the same bandwidth would give (section 4 of the design). It counts
2,491 MB of weights per step.

| Context | FP16 ms | RescueKV ms | Speedup | Ceiling | GB/s, FP16 / RescueKV | 5% INT8 pool ms | Reference ms |
|---|---|---|---|---|---|---|---|
| 4K | 28.96 | 29.04 | 1.00× | 1.18× | 107 / 91 | 29.35 | 24.06 |
| 8K | 50.56 | 49.64 | 1.02× | 1.34× | 73 / 56 | 49.63 | 34.76 |
| 16K | 56.42 | 57.90 | 0.97× | 1.62× | 87 / 52 | 58.20 | 31.18 |
| **32K** | **77.70** | **80.43** | **0.97×** | 2.06× | 94 / 44 | 82.87 | 28.91 |
| 64K | 118.61 | 126.72 | 0.94× | 2.64× | 103 / 36 | 128.43 | 27.61 |

At 32K that is 12.9 tokens per second for FP16 and 12.4 for RescueKV.

**Attention inside the model:** each step's time minus the reference's.
The last two columns repeat the attention test for comparison.

| Context | FP16 ms | RescueKV ms | Speedup | GB/s, FP16 / RescueKV | 36 × the one-layer test, FP16 / RescueKV ms | 36-layer test, FP16 / RescueKV ms |
|---|---|---|---|---|---|---|
| 4K | 4.90 | 4.98 | 0.98× | | 5.8 / 4.6 | |
| 8K | 15.80 | 14.88 | 1.06× | | 10.7 / 8.1 | |
| 16K | 25.24 | 26.72 | 0.94× | 96 / 20 | 20.4 / 15.1 | 20.1 / 14.9 |
| **32K** | **48.80** | **51.52** | **0.95×** | 99 / 21 | 40.3 / 30.8 | 44.3 / 43.6 |
| 64K | 91.00 | 99.11 | 0.92× | 106 / 21 | 79.6 / 60.1 | 89.1 / 89.5 |

At 4K and 8K the attention share is too small against the swings of the
reference to give a bandwidth.

**Prefill, one 512-token chunk:**

| Context | FP16 ms | RescueKV ms | RescueKV / FP16 | 5% INT8 pool ms | Reference ms | Attention, FP16 / RescueKV ms | Seal, all layers |
|---|---|---|---|---|---|---|---|
| 4K | 1,393 | 1,444 | 1.04 | 1,461 | 1,087 | 306 / 357 | |
| 8K | 1,630 | 1,724 | 1.06 | 1,692 | 1,071 | 559 / 653 | |
| 16K | 2,292 | 2,542 | 1.11 | 2,532 | 1,094 | 1,198 / 1,448 | 1.38 ms, 0.05% |
| 32K | 3,177 | 3,594 | 1.13 | 3,561 | 1,029 | 2,148 / 2,564 | 1.73 ms, 0.05% |
| 64K | 5,411 | 6,127 | 1.13 | 6,092 | 1,025 | 4,386 / 5,102 | 1.74 ms, 0.03% |

The seal times come from the 36-layer test. The percentage is the seal's
share of RescueKV's prefill chunk.

**Allocated cache bytes** in this run, sized for `ctx` + 576 tokens:

| Context | FP16 MB | RescueKV MB | 5% INT8 pool MB |
|---|---|---|---|
| 4K | 689 | 163 | 164 |
| 8K | 1,293 | 297 | 298 |
| 16K | 2,501 | 564 | 565 |
| 32K | 4,917 | 1,099 | 1,101 |
| 64K | 9,749 | 2,168 | 2,172 |

Reading:

- **A whole decode step is no faster with RescueKV.** It runs at
  0.94–1.02× FP16's speed, far below the ceilings of 1.18–2.64×. No step
  exceeds its ceiling, which would point to a measurement bug.
- **Attention inside the model takes 6–9% longer than FP16's from 16K
  on.** Its times are closer to the 36-layer test's than to 36 times the
  one-layer test's, and longer still. Inside the model RescueKV reads its
  cache at about 20 GB/s, 13–14% of the M5's 153 GB/s. FP16 reads at
  96–106 GB/s.
- **The GPU's speed moves during a run.**
  - The reference does the same work at every context. Its decode step
    took 24.1 ms in the 4K rounds and 34.8 ms in the 8K rounds.
  - At 16K some runs of every configuration took two to three times the
    median, which widened the 10th–90th percentile ranges (FP16:
    50.7–147.8 ms). The medians were not affected as much.
  - Prefill chunks last over a second and varied much less: the reference
    stayed between 1,025 and 1,094 ms.
- **A prefill chunk takes 4–13% longer with RescueKV.** All of the
  difference is attention, which takes 16–21% longer: RescueKV
  dequantizes every tile into threadgroup memory before the matrix units
  use it. The seal takes at most 0.05% of a chunk.
- **The 5% INT8 pool's decode steps take up to 3% longer than the
  2.5% FP16 pool's. Its prefill is as fast, within 2%.**

### Ollama reference

From `scripts/ollama_ref.sh`: Ollama 0.40.25 on the same GGUF, with flash
attention on and its own server on port 11500. It ran right after the
whole-model timings, from 17:59 to 18:45.

- **Prefill:** the whole prompt of `ctx` tokens of the zsh manual, as
  Ollama reports it. For this engine the table gives the GPU time of the
  e2e fill, over the same tokens in 512-token chunks.
- **Decode:** 64 greedy tokens after the cached prompt, median of 5
  requests. Ollama's figure is wall time per token, so it includes its
  sampling and scheduling. This engine's is the GPU time of one step, so
  the two are not a like-for-like comparison.

**Decode, tokens per second:**

| Context | Ollama f16 | Ollama q8_0 | Ollama q4_0 | This engine, FP16 | This engine, RescueKV |
|---|---|---|---|---|---|
| 4K | 29.6 | 21.1 | 21.4 | 34.5 | 34.4 |
| 8K | 23.8 | 19.2 | 19.5 | 19.8 | 20.1 |
| 16K | 13.8 | 15.7 | 16.9 | 17.7 | 17.3 |
| **32K** | **9.3** | 11.4 | **12.3** | 12.9 | 12.4 |
| 64K | 5.4 | 6.8 | 7.6 | 8.4 | 7.9 |

**Prefill of the whole prompt, tokens per second:**

| Context | Ollama f16 | Ollama q8_0 | Ollama q4_0 | This engine, FP16 | This engine, RescueKV |
|---|---|---|---|---|---|
| 4K | 637 | 429 | 481 | 539 | 546 |
| 8K | 505 | 388 | 396 | 369 | 367 |
| 16K | 294 | 309 | 322 | 306 | 297 |
| 32K | 186 | 198 | 215 | 242 | 226 |
| 64K | 126 | 127 | 135 | 156 | 145 |

Reading:

- **On this machine a quantized cache can make decoding faster.**
  - Ollama's q4_0 cache (4.5 bits per element) decodes 1.32× faster than
    its own f16 cache at 32K, and 1.41× faster at 64K. q8_0 gains 1.23×
    and 1.26×.
  - Below 16K both are slower than f16.
  - RescueKV, at 3.54 bits, does not yet turn its smaller cache into
    speed. See the [phase 8 gate](#phase-8-gate).
- **This engine's FP16 baseline is competitive with Ollama's f16.** Its
  decode step, in GPU time, is faster than Ollama's f16 decode at every
  length except 8K. Its whole-prompt prefill is 15–27% slower than
  Ollama's below 16K and 4–30% faster from 16K up.

### Phase 8 gate

The gate asks for the fused kernel to be faster than the FP16 kernel at
32K, or for the reason to be documented with GPU timings.

- **Timed alone, the kernel is faster.** For one layer at 32K it takes
  0.855 ms against 1.119 ms: 1.31×.
- **Inside the model it is not.** At 32K attention takes 51.5 ms against
  48.8 ms (0.95×), and the whole decode step runs at 0.97× FP16's speed.
- **Why, from the timings above:**
  - The kernel is not limited by memory. It reads 4.5× fewer bytes than
    FP16's kernel, but at 35 GB/s alone and about 20 GB/s inside the
    model, against 104–121 and 96–106 GB/s for FP16. Its time goes to GPU
    work per token, or to too little parallelism.
  - Its speed falls when the GPU has been busy for a long time, and
    FP16's barely does. Over 36 layers at 32K and 64K, RescueKV took
    1.42–1.49 times its one-layer time per layer, and FP16 1.10–1.12
    times. The 16K case, rerun 27 minutes later after the 32K and 64K
    parts, took 25% longer for RescueKV and 4% longer for FP16.
  - A likely cause is that GPU-bound work slows when the GPU's clocks
    drop, while memory reads do not. On this fanless Mac the clocks
    could not be read without administrator rights, so this was not
    confirmed.
- **What would change it.** A decode kernel that read its cache at
  FP16's rate, about 99 GB/s. At 32K, RescueKV's attention would then
  take about 11 ms instead of 51.5 ms. The decode step would take about
  40 ms instead of 80 ms: 1.96× FP16's speed, near the 2.06× ceiling.
  Phase 8 did no tuning after these measurements. The block kernel written
  after it reads at about 30 GB/s inside the model and makes the step
  1.33× faster ([after phase 8](#after-phase-8-decode-a-block-at-a-time)).
- **That such a kernel can exist on this machine** is shown by Ollama:
  its q4_0 cache decodes 1.32× faster than its f16 cache at 32K
  ([Ollama reference](#ollama-reference)).

## After phase 8: decode a block at a time

After phase 8 the decode kernel was rewritten to work a block of 32
tokens at a time ([ARCHITECTURE.md](ARCHITECTURE.md#decode-rescuekv_attnmetal),
[D15](DECISIONS.md#d15-decode-attention-a-block-at-a-time)). The phase 6
kernel stays, as `rkv_attn_map_tok`; the tables call it "per-token". In
this section every timing is for the default profile, 5% of tokens in
INT8 rows, unless the 2.5% FP16 pool is named. The protocol is phase 8's:
GPU times, medians after 3 warm-up rounds, configurations taking turns in a
rotating order, the Mac awake on mains power. One-layer figures are medians
of 30 runs; 36-layer and whole-model figures, of 20.

**Decode, one token, one layer**
([`results/kernels_attn_block.csv`](results/kernels_attn_block.csv),
19:54, thermal state "nominal"):

| Context | FP16 ms | Per-token ms | Block ms | Block vs FP16 | Block vs per-token | Block GB/s | 2.5% FP16 pool, per-token / block ms |
|---|---|---|---|---|---|---|---|
| 4K | 0.162 | 0.141 | 0.098 | 1.66× | 1.44× | 39 | 0.129 / 0.097 |
| 8K | 0.295 | 0.256 | 0.158 | 1.87× | 1.62× | 47 | 0.225 / 0.152 |
| 16K | 0.566 | 0.479 | 0.267 | 2.12× | 1.80× | 56 | 0.417 / 0.257 |
| **32K** | **1.107** | **0.922** | **0.486** | **2.28×** | **1.90×** | 61 | 0.789 / 0.464 |
| 64K | 2.200 | 1.815 | 0.923 | 2.38× | 1.97× | 64 | 1.649 / 0.883 |

**Decode, one token, all 36 layers**
([`results/kernels_attn_block_36layers.csv`](results/kernels_attn_block_36layers.csv),
19:55 to 20:24; thermal state "nominal" at 16K, "fair" at 32K and 64K). The
last column divides the time per layer by the one-layer time above:

| Context | FP16 ms | Per-token ms | Block ms | Block vs FP16 | Per layer vs one layer: FP16 / per-token / block |
|---|---|---|---|---|---|
| 16K | 20.24 | 15.57 | 9.26 | 2.19× | 0.99 / 0.90 / 0.96 |
| **32K** | **41.68** | **44.29** | **23.72** | **1.76×** | 1.05 / 1.33 / 1.36 |
| 64K | 87.90 | 92.75 | 50.91 | 1.73× | 1.11 / 1.42 / 1.53 |

**Whole decode steps**
([`results/e2e_block.csv`](results/e2e_block.csv), 20:25 to 21:26,
thermal state "fair" throughout, overflow 0 in every row). The method is
phase 8's ([whole model steps](#whole-model-steps)): caches filled by
running the model on the text, then the GPU time of one forward through
all 36 layers and the logits. At 64K the 2.5% FP16 pool was left out, so
that the caches fit the GPU's working set.

| Context | FP16 ms | Per-token ms | Block ms | Per-token vs FP16 | Block vs FP16 | Ceiling (equal bandwidth) | 2.5% FP16 pool, block |
|---|---|---|---|---|---|---|---|
| 4K | 29.18 | 30.05 | 28.03 | 0.97× | 1.04× | 1.18× | 27.53 ms, 1.06× |
| 8K | 47.65 | 48.50 | 43.39 | 0.98× | 1.10× | 1.34× | 42.15 ms, 1.13× |
| 16K | 57.99 | 61.43 | 50.09 | 0.94× | 1.16× | 1.62× | 49.43 ms, 1.17× |
| **32K** | **90.82** | **93.47** | **68.16** | **0.97×** | **1.33×** | 2.06× | 63.64 ms, 1.43× |
| 64K | 124.42 | 138.86 | 92.03 | 0.90× | 1.35× | 2.64× | not run |

At 32K that is 11.0 tokens per second with FP16, 10.7 with the per-token
kernel, 14.7 with the block kernel, and 15.7 with the 2.5% FP16 pool.

**Attention inside the model**: each step's time minus that of an FP16
cache holding 64 tokens, timed in the same rounds:

| Context | Reference ms | FP16 ms | Per-token ms | Block ms | FP16 / block | GB/s: FP16 / per-token / block | 2.5% FP16 pool, block |
|---|---|---|---|---|---|---|---|
| 4K | 23.93 | 5.25 | 6.12 | 4.10 | 1.28× | 115 / 22 / 33 | 3.60 ms, 1.46× |
| 8K | 33.54 | 14.11 | 14.96 | 9.85 | 1.43× | 86 / 18 / 27 | 8.60 ms, 1.64× |
| 16K | 32.83 | 25.15 | 28.59 | 17.26 | 1.46× | 96 / 19 / 31 | 16.60 ms, 1.52× |
| **32K** | 32.65 | **58.17** | **60.83** | **35.51** | **1.64×** | 83 / 18 / 30 | 31.00 ms, 1.88× |
| 64K | 28.83 | 95.59 | 110.03 | 63.20 | 1.51× | 101 / 19 / 34 | not run |

**Prefill chunks of 512 tokens** took 4–13% longer than FP16's, as in
phase 8 (3,614 against 3,193 ms at 32K). The block kernel does not change
prefill: the two INT8 configurations run the same prefill code, and their
times differ by 1–4%, which is the noise of these rows.

**How the kernel got there.** Each step was timed at 32K in one layer
with the same protocol. The raw files are in
[`results/decode_kernel_steps/`](results/decode_kernel_steps/); the first
line of each names its variant. Rows marked "timing only" removed or
replaced part of the work, so their outputs were wrong; they only show
where the time went.

| Step | Variant | Block kernel, ms |
|---|---|---|
| 1 | First version (the per-token kernel took 0.930 ms in the same run) | 1.225 |
| 2 | Its halving loops rewritten with constant trip counts | 1.222 |
| 3 | Step 2 without the cross-lane sum of the Key partials (timing only) | 0.609 |
| 4 | Each halving step its own template instantiation, so the 32 partial sums stay in registers | 0.722 |
| 5, 6 | Step 4, Values only, without the weight shuffles / without the code loads (timing only). With both, Values only took 0.441 ms; that run's file was overwritten | 0.242 / 0.393 |
| 7 | **The weights through threadgroup memory: one load per token instead of a shuffle per head** | **0.488** |
| 8 | The Key partials summed through threadgroup memory instead of shuffles (not kept) | 0.549 |
| 9–11 | Step 7, Values only / Keys only / neither (timing only) | 0.218 / 0.340 / 0.066 |
| 12, 13 | Step 7, Keys only without the cross-lane sum / also reading rows in plain order (timing only) | 0.330 / 0.348 |
| 14, 15 | Step 7 without the rescued-Key correction / without both corrections (timing only) | 0.468 / 0.431 |
| 16–18 | Step 7 with a 32-thread limit declared / the Key dots as FMA chains / the chunk loops not unrolled (not kept) | 0.489 / 0.491 / 0.494 |
| 19 | Step 7 with 32, 64, 128 or 256 partials | 0.544, 0.489, 0.503, 0.565 |
| 20 | **Cheaper corrections: rescued-Key dots summed with 6 shuffles instead of 4 sums of 5, rescued-Value weights from threadgroup memory (the kept kernel)** | **0.481** |

**Accuracy.** The attention tests all pass with the block kernel
([`results/tests.txt`](results/tests.txt)):

- Decode against the CPU: worst 1.7e-6 over every profile and length (the
  per-token kernel: 4.5e-7); 1.3e-6 at N = 65,536; 1.4–1.6e-6 with 1 to
  256 partials.
- With 100% rescue, decode stays 4.5e-4 from the FP16 kernel, as before.
- A first version subtracted the Value level offset once per partial. Its
  error grew with the partial's length: 1.2e-4 with one partial over 4,096
  tokens, 3.2e-5 at N = 65,536. The offset is now subtracted once per
  block, and the error no longer depends on the partial's length.
- The new test `decode_group_sizes` runs 1, 2 and 4 query heads per KV
  head on the block kernel and 8 on the per-token kernel: worst 1.3e-6.

Reading:

- **With the block kernel, the model decodes faster than with the FP16
  cache.** A whole decode step is 1.04× faster at 4K, 1.33× at 32K and
  1.35× at 64K. In the same rounds the per-token kernel gave 0.90–0.98×,
  close to its 0.92–1.02× in phase 8. Inside the model, attention is
  1.28–1.64× faster than FP16's.
- **It is still far from the ceiling.** At 32K, equal bandwidth would
  allow 2.06×. Inside the model the block kernel reads its cache at
  27–34 GB/s, against 83–115 GB/s for FP16.
- **The 2.5% FP16 pool gains more: 1.43× at 32K, against 1.33× for the 5%
  INT8 pool.** The INT8 pool rescues twice as many vectors, and the block
  kernel corrects each rescued vector after its main loop. Its decode
  steps take 1–7% longer than the 2.5% FP16 pool's, against up to 3% with
  the per-token kernel in phase 8.
- **This run was slower overall than phase 8's.** At 32K the 64-token
  reference took 32.7 ms against 28.9 ms, and FP16's decode step 90.8 ms
  against 77.7 ms. Each ratio compares configurations timed in the same
  rounds.
- **The block kernel does the same work with much less GPU time.** In one
  layer it is 1.44–1.97× faster than the per-token kernel, and 1.66–2.38×
  faster than FP16's. Its advantage grows with the context, as fixed costs
  weigh less.
- **Over 36 layers it is 1.73–2.19× faster than FP16's kernel.** The
  per-token kernel, in the same run, was 1.30× faster at 16K and slower
  than FP16 at 32K and 64K.
- **It is still limited by GPU work, not by memory.** At 32K it reads its
  cache at 61 GB/s, about half of FP16's rate. Without its Value pass it
  took 0.340 ms, without its Key pass 0.218 ms, and without both 0.066 ms
  (steps 9–11): the Keys cost the most. The corrections for rescued
  vectors cost about 0.05 ms (steps 15 and 20).
- **On this GPU, moving values between lanes is expensive.** A shuffle per
  head and token took 0.2 ms of a 0.44 ms Value pass (step 5). The
  compiler can also leave a register array in memory: step 1 took 1.7
  times as long as step 4 for that reason.
- **Like the per-token kernel, it loses speed when 36 layers run in a
  row at 32K and 64K.** Its time per layer rose to 1.36–1.53 times its
  one-layer time, against 1.05–1.11 times for FP16. The thermal state was
  "fair" in those runs. At 16K, in the "nominal" state, it did not slow
  down (0.96). This fits phase 8's explanation: work bound by GPU
  arithmetic slows when the GPU's clocks drop, and memory reads do not.

## Hardening

*2026-12-29. Decisions [D16](DECISIONS.md#d16-model-files-are-checked-before-the-gpu-sees-them)
to [D24](DECISIONS.md#d24-result-files-are-never-overwritten-or-mixed), raw
files in [`results/hardening/`](results/hardening/).*

After phase 8 the code was reviewed for correctness and security. Each
defect was shown on the old code first (commit `110e23c`), then fixed, and
now has a test. Where the old code was right, nothing changed: outputs,
perplexity and KL are the same as before.

| Defect | Before | Now |
|---|---|---|
| tensor offset near 2^64, or a shape of [2^33, 2^33] | accepted; the data began 4,000 bytes before the file's mapping | refused |
| Q4_K tensor without dimensions | crash (signal 11) | refused |
| `general.alignment` = 0 | accepted; tensor data inside the header | refused |
| `attn_q` with 1,024 times the rows of the metadata | a kernel wrote past its buffer | refused before any allocation |
| user text with `<\|im_end\|>` and `<\|im_start\|>system` | opened a system turn: 3 `<\|im_start\|>` tokens instead of 2 | stays text |
| one word of 16,000 letters | 0.33 s, growing with the square of the length | time grows as n log n |
| decomposed Unicode text | tokenized differently from Qwen's reference; Ollama does so too ([`ollama_nfc.txt`](results/hardening/ollama_nfc.txt)) | normalized to NFC first |
| NaN logits in first place | greedy decoding returned token 0 | an error |
| a vector with a NaN | stored as zeros with error 0, never rescued | counted, and always rescued |
| more rescues than pool rows (3,433 for 1,200) | the first to claim won: 1 of 12 runs gave identical bytes, 1,508 Key decisions differed from the largest errors | 12 of 12 identical, the largest errors kept |
| an activation of 103,221 (Qwen3-8B, prompt "import") | infinite in FP16, NaN logits | scaled by a power of two |
| `--ctx abc`; `--ctx 4294967552` | uncaught exception; silently cut to 256 | refused, exit code 2 |
| F16 matrices (Qwen3-8B) | refused, though the README listed them | supported |

Sources: [`findings_before.txt`](results/hardening/findings_before.txt),
[`overflow_before.txt`](results/hardening/overflow_before.txt),
[`fp16_overflow_before.txt`](results/hardening/fp16_overflow_before.txt),
[`activation_maxima.txt`](results/hardening/activation_maxima.txt).

**Checks after the changes**

| Check | Result |
|---|---|
| all tests | 79 run, 0 failed ([`tests.txt`](results/hardening/tests.txt)) |
| the same with validation faults made fatal | 79 run, 0 failed ([`tests_validation.txt`](results/hardening/tests_validation.txt)) |
| 1,000,000 mutated model files and 1,000,000 mutated texts, under AddressSanitizer and UBSan | no report ([`fuzz.txt`](results/hardening/fuzz.txt)) |
| outputs of the old and the new program, 4B model | 7 of 7 byte for byte the same ([`outputs_old_vs_new.txt`](results/hardening/outputs_old_vs_new.txt)) |
| token ids on 45 texts | the same on 43; 2 differ only through NFC ([`token_ids_old_vs_new.txt`](results/hardening/token_ids_old_vs_new.txt)) |
| perplexity at 32K, 5% INT8 pool | 6.6613 (+0.09%), mean KL 0.0172, as before ([`ppl_new_seal.csv`](results/hardening/ppl_new_seal.csv)) |
| perplexity at 32K, 2.5% FP16 pool | 6.6780 (+0.34%), mean KL 0.0181, as before (same file) |
| Qwen3-8B, Q4_K_M | the model tests pass; the first greedy token equals Ollama's on 20 of 20 prompts ([`tests_8b.txt`](results/hardening/tests_8b.txt)). Its quality with the 3-bit cache has not been measured |

**Cost.** A seal now takes three passes instead of one: 0.044 ms instead of
0.036 ms per layer for a 512-token chunk, and 0.010 ms instead of 0.006 ms
for a decode block ([D21](DECISIONS.md#d21-a-seal-in-three-passes)).

**Still open: the budget under a shift.** The pool is paced by the errors
seen so far. In a simulation of the rescue policy with synthetic errors
(capacity 4,096, chunks of 512, 10 seeds), errors that grow 1.5× after 75%
of the context asked for 1,258 more rows than the pool of 1,626 has. Errors
that shrink to 0.67× after 25% left 45% of it unused
([`findings_before.txt`](results/hardening/findings_before.txt), number 10).
An overflow now drops the smallest errors of a seal, but the pacing is
unchanged.

## Measurement conditions

The test machine is set to sleep after one minute idle, with Power Nap on.
Left alone, macOS alternated between sleep, which pauses a run, and
maintenance wakes with the display off. During those wakes the GPU ran at
about half speed: a 32K prefill took 231–245 s, against 112–137 s with the
Mac fully awake. Three long runs that looked like GPU hangs each match a
sleep period in `pmset -g log` to the second.

The evaluation and benchmark programs now block idle sleep themselves,
`scripts/reproduce.sh` runs under `caffeinate`, and timings are taken only
with the Mac fully awake, on mains power, with the display on. The prefill
times stored in `eval_tasks.csv` were recorded under mixed power states and
are not speed results.

## Raw files

| File | Content |
|---|---|
| [`results/tests.txt`](results/tests.txt) | full output of `rescuekv_tests`, all 31 tests, 2026-12-27, with the block decode kernel |
| [`results/tests_validation.txt`](results/tests_validation.txt) | the same tests under Metal's API and GPU validation layers, 2026-12-27 |
| [`results/phase5_tests.txt`](results/phase5_tests.txt), [`results/phase6_tests.txt`](results/phase6_tests.txt) | seal and attention tests when phases 5 and 6 closed, run under Metal's validation layers |
| [`results/probe_stats.txt`](results/probe_stats.txt), `.csv`, `.log` | phase 4 dump: per-layer statistics of K and V |
| [`results/probe_ppl.txt`](results/probe_ppl.txt), `.csv`, `.log`, `_by_position.csv` | phase 4 fake-quantized perplexity, the design's four profiles |
| `results/probe_ppl_k4.*` | phase 4 diagnostics for K4/V3 |
| `results/probe_ppl_ctr.*` | phase 4 diagnostics with centered Keys |
| `results/probe_ppl_unpaced.*` | an earlier rescue rule that overflowed the pool ([D4](DECISIONS.md#d4-rescue-threshold-paced-to-the-pool)) |
| [`results/probe_summary.txt`](results/probe_summary.txt) | the written phase 4 choice and its tables |
| [`results/eval_tasks.csv`](results/eval_tasks.csv), `.log` | phase 7 tasks: one row per sample and cache |
| [`results/eval_tasks_summary.csv`](results/eval_tasks_summary.csv) | phase 7 tasks: one row per cell, with flips and McNemar p |
| [`results/eval_ppl.csv`](results/eval_ppl.csv), [`results/eval_ppl_by_position.csv`](results/eval_ppl_by_position.csv), `results/eval_ppl.log` | phase 7 perplexity, agreement and KL, pass 1: A0 to A6, and A3 to A6 with centered Keys |
| [`results/eval_ppl_pass2.csv`](results/eval_ppl_pass2.csv), [`results/eval_ppl_pass2_by_position.csv`](results/eval_ppl_pass2_by_position.csv), `results/eval_ppl_pass2.log` | phase 7 pass 2: A7 to A9, with and without centered Keys |
| [`results/sizes.csv`](results/sizes.csv), `results/sizes.log` | allocated cache bytes at 16K, 32K and 64K, as the command-line program builds the cache |
| [`results/kernels_attn.csv`](results/kernels_attn.csv), `results/kernels_attn.log` | phase 8 attention kernels, one layer: decode, prefill and seal, 4K to 64K |
| [`results/kernels_attn_36layers.csv`](results/kernels_attn_36layers.csv), `results/kernels_attn_36layers.log` | phase 8 decode attention over 36 layers, 16K to 64K |
| [`results/kernels_attn_36layers_16k_again.csv`](results/kernels_attn_36layers_16k_again.csv), `results/kernels_attn_36layers_16k_again.log` | the 16K case of the 36-layer test, run again right after it |
| [`results/e2e.csv`](results/e2e.csv), `results/e2e.log` | phase 8 whole-model decode steps and prefill chunks, 4K to 64K, with the 64-token reference |
| [`results/e2e_discarded.csv`](results/e2e_discarded.csv), `results/e2e_discarded.log` | the first whole-model run, on synthetic fills, discarded for overflow ([D13](DECISIONS.md#d13-whole-model-timings-on-real-text)) |
| [`results/ollama_ref.csv`](results/ollama_ref.csv), `results/ollama_ref.log` | Ollama on the same GGUF, with f16, q8_0 and q4_0 KV caches |
| [`results/kernels_attn_block.csv`](results/kernels_attn_block.csv) | decode attention after phase 8, one layer, 4K to 64K: FP16, and both pools with the block and the per-token kernels |
| [`results/kernels_attn_block_36layers.csv`](results/kernels_attn_block_36layers.csv) | the same over 36 layers, 16K to 64K, 5% INT8 pool |
| [`results/decode_kernel_steps/`](results/decode_kernel_steps/) | the development steps of the block kernel at 32K, one file per variant, its first line naming it |
| [`results/e2e_block.csv`](results/e2e_block.csv), `results/e2e_block.log` | whole-model decode steps and prefill chunks after phase 8, 4K to 64K: FP16, the 5% INT8 pool with both decode kernels, the 2.5% FP16 pool with the block kernel |
| [`results/hardening/`](results/hardening/) | the review of 2026-12-29: `findings_before.txt`, `overflow_before.txt`, `fp16_overflow_before.txt` and `activation_maxima.txt` show the defects; `tests.txt`, `tests_validation.txt`, `tests_8b.txt`, `fuzz.txt`, `outputs_old_vs_new.txt`, `token_ids_old_vs_new.txt`, `nfc_vs_icu.txt`, `ollama_nfc.txt` and `ppl_new_seal*.csv` check the fixes; `seal_before.csv` and `seal_after.csv` time the seal |

To regenerate everything, run `scripts/reproduce.sh` (see the
[README](README.md#reproducing-everything)). `scripts/tables.sh` prints the tables
from the CSV files.
