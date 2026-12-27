#!/bin/zsh
# One command for every number in README.md.
#
#   scripts/reproduce.sh [--metal-cpp DIR] [--model GGUF] [--skip-probe] [--skip-tasks] [--skip-ollama]
#
#   1. Build (Release) and run the test suite, then run it again under the
#      Metal API and shader validation layers.
#   2. Text: MANWIDTH=80 man zshall | col -b, checked against the SHA-256 the
#      README was measured on (another zsh version gives another text).
#   3. Phase 4 probe: quantizer statistics, fake-quantized perplexity.
#   4. Phase 7 quality: perplexity, top-1 agreement and KL divergence of the
#      ablations, then the long-context tasks (about 5 hours; --skip-tasks).
#   5. Phase 8 speed: kernels, whole decode and prefill steps, and the Ollama
#      reference (--skip-ollama), with the decode kernel phase 8 measured.
#   6. After phase 8: the block decode kernel against that kernel, in one
#      layer, over 36 layers and in whole steps.
# Raw CSV files and logs go to results/. On the M5 MacBook Air the README was
# measured on, everything takes roughly 12.5 hours. Run it on mains power with
# nothing else using the GPU.
#
# The script keeps the Mac awake (caffeinate, part of macOS) for the whole
# run, and keeps the display on during the timing steps. A Mac that sleeps
# pauses the run, and while it does background work with the display off
# (Power Nap) its GPU runs at about half speed.
#
# Defaults: metal-cpp from build/CMakeCache.txt or $METAL_CPP_DIR; the model
# is the GGUF behind Ollama's qwen3:4b-instruct-2507-q4_K_M (read only).
set -euo pipefail
if [ -z "${RESCUEKV_AWAKE:-}" ]; then
  RESCUEKV_AWAKE=1 exec /usr/bin/caffeinate -i -s "$0" "$@"
fi
cd "${0:A:h}/.."

ZSHALL_SHA=e7f50da3156d389bc07febd72a80aa6c488473c7b41a4f0a66a71cf434addd7d
TAG=qwen3:4b-instruct-2507-q4_K_M
METAL_CPP=${METAL_CPP_DIR:-}
MODEL=""
SKIP_PROBE=0 SKIP_TASKS=0 SKIP_OLLAMA=0
while [ $# -gt 0 ]; do
  case "$1" in
    --metal-cpp) METAL_CPP="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --skip-probe) SKIP_PROBE=1; shift ;;
    --skip-tasks) SKIP_TASKS=1; shift ;;
    --skip-ollama) SKIP_OLLAMA=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
if [ -z "$METAL_CPP" ] && [ -f build/CMakeCache.txt ]; then
  METAL_CPP=$(sed -n 's/^METAL_CPP_DIR:PATH=//p' build/CMakeCache.txt)
fi
[ -f "$METAL_CPP/Metal/Metal.hpp" ] || { echo "pass --metal-cpp <dir with Metal/Metal.hpp>" >&2; exit 1; }
if [ -z "$MODEL" ]; then
  MODEL=$(ollama show --modelfile "$TAG" 2>/dev/null | awk '/^FROM \//{print $2; exit}')
fi
[ -f "$MODEL" ] || { echo "pass --model <qwen3 gguf>" >&2; exit 1; }
mkdir -p results

step() { print "\n== $(date '+%H:%M:%S') $*"; }
# Long runs: an evaluation that finishes no forward pass for 15 minutes (for
# example because the lid was closed) exits with code 3, and is started again
# here; it resumes where it stopped. Exit 75 is the same for one command
# buffer, when RESCUEKV_GPU_TIMEOUT is set.
retry() {
  local rc
  for i in $(seq 1 20); do
    rc=0
    "$@" || rc=$?
    [ $rc -eq 75 ] || [ $rc -eq 3 ] || return $rc
    print "   (no progress; starting again)"
  done
  return 1
}

# ---- 1. build and tests ---------------------------------------------------------
step "build"
cmake -B build -DMETAL_CPP_DIR="$METAL_CPP" -DCMAKE_BUILD_TYPE=Release > results/build.log
cmake --build build -j 2>&1 | tee -a results/build.log | grep -E "warning|error" || true
step "tests"
./build/rescuekv_tests 2>&1 | tee results/tests.txt | grep -E "^\[ (OK|FAIL)|tests,"
step "tests under MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 ./build/rescuekv_tests 2>&1 | tee results/tests_validation.txt |
  grep -E "^\[ (OK|FAIL)|tests,|[Vv]alidation|[Ii]nvalid"

# ---- 2. text -----------------------------------------------------------------------
step "text"
MANWIDTH=80 man zshall 2>/dev/null | col -b > build/zshall.txt
sha=$(shasum -a 256 build/zshall.txt | cut -d' ' -f1)
if [ "$sha" != "$ZSHALL_SHA" ]; then
  print "warning: build/zshall.txt has sha256 $sha, not $ZSHALL_SHA; quality numbers will differ slightly"
fi
TEXT=build/zshall.txt

# ---- 3. phase 4 probe --------------------------------------------------------------
if [ $SKIP_PROBE -eq 0 ]; then
  step "probe: quantizer statistics on 8192 tokens"
  retry ./build/rescuekv_probe stats --model "$MODEL" --text $TEXT --tokens 8192 --out results > results/probe_stats.log
  step "probe: fake-quantized perplexity on 32768 tokens"
  retry ./build/rescuekv_probe ppl --model "$MODEL" --text $TEXT --tokens 32768 --chunk 32 --out results --name probe_ppl \
    --profiles fp16,k3-v3-norot-l2-2.5,k3-v3-rot-l2-2.5,k4-v3-rot-l2-2.5,k8-v3-rot-l2-2.5 > results/probe_ppl.log
  retry ./build/rescuekv_probe ppl --model "$MODEL" --text $TEXT --tokens 32768 --chunk 32 --out results --name probe_ppl_k4 \
    --profiles fp16,k4-v3-rot-none,k4-v3-rot-l2-5,k4-v3-rot-l2-2.5-ctrk,k4lm-v3-rot-l2-2.5 > results/probe_ppl_k4.log
  retry ./build/rescuekv_probe ppl --model "$MODEL" --text $TEXT --tokens 32768 --chunk 32 --out results --name probe_ppl_ctr \
    --profiles fp16,k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-none-ctrk,k3lm-v3-rot-l2-2.5-ctrk,k4-v3-rot-none-ctrk > results/probe_ppl_ctr.log
fi

# ---- 4. phase 7 quality ------------------------------------------------------------
# Ablations A1-A6 as the design defines them (no centering), the chosen
# profile, and centered versions of A3, A5 and A6.
PASS1=k3-v3-norot-none,k3-v3-norot-l2-2.5,k3-v3-rot-none,k3-v3-rot-l2-2.5,k3-v3-rot-norm-2.5,k3-v3-rot-rand-2.5
PASS1=$PASS1,k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-none-ctrk,k3-v3-rot-norm-2.5-ctrk,k3-v3-rot-rand-2.5-ctrk
# A7-A9 with the best rule of pass 1 (L2), with and without centering.
PASS2=k4-v3-rot-l2-2,k3-v3-rot-l2-5,k3-v3-rot-l2-10,k3-v3-rot-l2-5-int8
PASS2=$PASS2,k4-v3-rot-l2-2-ctrk,k3-v3-rot-l2-5-ctrk,k3-v3-rot-l2-10-ctrk,k3-v3-rot-l2-5-int8-ctrk
# Both passes resume from their CSV after an interruption, so start from empty files.
rm -f results/eval_ppl.csv results/eval_ppl_by_position.csv results/eval_ppl_pass2.csv results/eval_ppl_pass2_by_position.csv
step "perplexity, top-1 agreement and KL: ablations A1-A6"
retry ./build/rescuekv_eval ppl --model "$MODEL" --text $TEXT --tokens 32768 --chunk 32 --group 5 \
  --profiles $PASS1 --out results --name eval_ppl > results/eval_ppl.log
step "perplexity, top-1 agreement and KL: ablations A7-A9"
retry ./build/rescuekv_eval ppl --model "$MODEL" --text $TEXT --tokens 32768 --chunk 32 --group 4 \
  --profiles $PASS2 --out results --name eval_ppl_pass2 > results/eval_ppl_pass2.log
if [ $SKIP_TASKS -eq 0 ]; then
  step "long-context tasks at 16K and 32K, 50 samples per cell (about 5 hours)"
  rm -f results/eval_tasks.csv
  retry ./build/rescuekv_eval tasks --model "$MODEL" --text $TEXT --ctx 16384,32768 --samples 50 --seed 1 \
    --profiles k3-v3-rot-l2-2.5-ctrk --out results/eval_tasks.csv > results/eval_tasks.log 2>&1
  tail -6 results/eval_tasks.log
fi

# ---- 5. phase 8 speed ----------------------------------------------------------------
# caffeinate -d keeps the display on, so the Mac stays fully awake while timing.
# Phase 8 timed the per-token decode kernel of phase 6. A profile ending in
# @tok still decodes with it; without @tok, decode uses the block kernel (6.).
P8_ATTN=k3-v3-rot-l2-2.5-ctrk@tok,k3-v3-rot-l2-5-ctrk@tok,k3-v3-rot-l2-10-ctrk@tok,k3-v3-rot-l2-5-int8-ctrk@tok
step "kernel timings, 4K-64K"
/usr/bin/caffeinate -d ./build/rescuekv_kernels attn --profiles $P8_ATTN --out results/kernels_attn.csv |
  tee results/kernels_attn.log
step "decode attention over all 36 layers, 16K-64K, then 16K again (about 30 minutes)"
/usr/bin/caffeinate -d ./build/rescuekv_kernels attn --layers 36 --ctx 16384,32768,65536 --chunk 1 \
  --profiles k3-v3-rot-l2-2.5-ctrk@tok,k3-v3-rot-l2-5-int8-ctrk@tok --out results/kernels_attn_36layers.csv |
  tee results/kernels_attn_36layers.log
/usr/bin/caffeinate -d ./build/rescuekv_kernels attn --layers 36 --ctx 16384 --chunk 1 \
  --profiles k3-v3-rot-l2-2.5-ctrk@tok --out results/kernels_attn_36layers_16k_again.csv |
  tee results/kernels_attn_36layers_16k_again.log
step "whole decode and prefill steps, 4K-64K (about an hour)"
/usr/bin/caffeinate -d ./build/rescuekv_kernels e2e --model "$MODEL" --text "$TEXT" \
  --profiles k3-v3-rot-l2-2.5-ctrk@tok,k3-v3-rot-l2-5-int8-ctrk@tok --out results/e2e.csv | tee results/e2e.log
if [ $SKIP_OLLAMA -eq 0 ]; then
  step "Ollama reference (f16, q8_0, q4_0 KV cache)"
  /usr/bin/caffeinate -d scripts/ollama_ref.sh --tag $TAG --gguf "$MODEL" --out results/ollama_ref.csv |
    tee results/ollama_ref.log
fi

# ---- 6. after phase 8: decode a block at a time ------------------------------------------
# The block decode kernel against the per-token kernel (@tok).
step "decode kernels, one layer, 4K-64K"
/usr/bin/caffeinate -d ./build/rescuekv_kernels attn --chunk 1 --runs 30 \
  --profiles k3-v3-rot-l2-5-int8-ctrk,k3-v3-rot-l2-5-int8-ctrk@tok,k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-l2-2.5-ctrk@tok \
  --out results/kernels_attn_block.csv | tee results/kernels_attn_block.log
step "decode kernels over all 36 layers, 16K-64K (about 30 minutes)"
/usr/bin/caffeinate -d ./build/rescuekv_kernels attn --layers 36 --ctx 16384,32768,65536 --chunk 1 \
  --profiles k3-v3-rot-l2-5-int8-ctrk,k3-v3-rot-l2-5-int8-ctrk@tok --out results/kernels_attn_block_36layers.csv |
  tee results/kernels_attn_block_36layers.log
step "whole decode and prefill steps with both decode kernels, 4K-64K (about an hour)"
/usr/bin/caffeinate -d ./build/rescuekv_kernels e2e --model "$MODEL" --text "$TEXT" \
  --profiles k3-v3-rot-l2-5-int8-ctrk,k3-v3-rot-l2-5-int8-ctrk@tok,k3-v3-rot-l2-2.5-ctrk \
  --out results/e2e_block.csv | tee results/e2e_block.log
step "done; raw results are in results/"
