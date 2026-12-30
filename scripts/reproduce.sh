#!/bin/zsh
# One command for every number in README.md.
#
#   scripts/reproduce.sh [--out DIR] [--quick] [--metal-cpp DIR] [--model GGUF]
#                        [--skip-tests] [--skip-probe] [--skip-quality]
#                        [--skip-tasks] [--skip-speed] [--skip-ollama]
#
#   1. Build (Release) and run the test suite, then run it again under the
#      Metal API and shader validation layers, which stop at the first fault.
#   2. Text: MANWIDTH=80 man zshall | col -b, checked against the SHA-256 the
#      README was measured on (another zsh version gives another text).
#   3. Phase 4 probe: quantizer statistics, fake-quantized perplexity.
#   4. Phase 7 quality: perplexity, top-1 agreement and KL divergence of the
#      ablations, then the long-context tasks (about 5 hours; --skip-tasks).
#   5. Phase 8 speed: cache sizes, kernels, whole decode and prefill steps, and
#      the Ollama reference (--skip-ollama), with the decode kernel phase 8
#      measured.
#   6. After phase 8: the block decode kernel (D15) against that kernel, in
#      one layer, over 36 layers and in whole steps.
#   7. The kernels in use now (D25 to D28): attention in one layer, whole steps
#      with the time of every kernel, steps without a break with the GPU's clock
#      and energy, and 1,000 repeats of a step compared bit by bit.
#
# Every run writes its CSV files and logs to a folder of its own,
# results/run_<date>_<time> unless --out names one. Nothing is overwritten:
# each program refuses to write to a file that exists. Called again with the
# --out of a run that was interrupted, step 4 continues where it stopped, and
# the steps already done have to be skipped with the options above.
# scripts/tables.sh DIR prints the tables of a run.
#
# --quick shrinks every step to a few seconds or minutes. It checks that the
# script works; its numbers mean nothing.
#
# On the M5 MacBook Air the README was measured on, everything takes roughly
# 12.5 hours. Run it on mains power with nothing else using the GPU. The
# script keeps the Mac awake (caffeinate, part of macOS) for the whole run, and
# keeps the display on during the timing steps. A Mac that sleeps pauses the
# run, and while it does background work with the display off (Power Nap) its
# GPU runs at about half speed.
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
MODEL="" OUT="" QUICK=0
typeset -A SKIP
while [ $# -gt 0 ]; do
  case "$1" in
    --metal-cpp|--model|--out)
      [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }
      case "$1" in
        --metal-cpp) METAL_CPP="$2" ;;
        --model) MODEL="$2" ;;
        --out) OUT="$2" ;;
      esac
      shift 2 ;;
    --quick) QUICK=1; shift ;;
    --skip-tests|--skip-probe|--skip-quality|--skip-tasks|--skip-speed|--skip-ollama) SKIP[${1#--skip-}]=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
part() { [ -z "${SKIP[$1]:-}" ]; }
if [ -z "$METAL_CPP" ] && [ -f build/CMakeCache.txt ]; then
  METAL_CPP=$(sed -n 's/^METAL_CPP_DIR:PATH=//p' build/CMakeCache.txt)
fi
[ -f "$METAL_CPP/Metal/Metal.hpp" ] || { echo "pass --metal-cpp <dir with Metal/Metal.hpp>" >&2; exit 1; }
if [ -z "$MODEL" ]; then
  MODEL=$(ollama show --modelfile "$TAG" 2>/dev/null | awk '/^FROM \//{print $2; exit}')
fi
[ -f "$MODEL" ] || { echo "pass --model <qwen3 gguf>" >&2; exit 1; }
if [ -z "$OUT" ]; then
  OUT=results/run_$(date '+%Y%m%d_%H%M%S')
  mkdir -p results
  mkdir "$OUT"
else
  mkdir -p "$OUT"
fi

# The full sizes, and those of --quick.
STATS_TOKENS=8192 PPL_TOKENS=32768 TASK_CTX=16384,32768 SAMPLES=50
SPEED_CTX=4096,8192,16384,32768,65536 LAYER_CTX=16384,32768,65536 AGAIN_CTX=16384 SIZE_CTX=16384,32768,65536
NOW_CTX=512,1024,2048,4096,8192,16384,32768,65536 REPEAT_CTX=32768 REPEATS=1000
RUNS=() BLOCK_RUNS=(--runs 30) OLLAMA=() STEP_RUNS=(--runs 12 --warm 2 --by-kernel 4 --sustained 6 --seconds 2)
if [ $QUICK -eq 1 ]; then
  STATS_TOKENS=1024 PPL_TOKENS=2048 TASK_CTX=4096 SAMPLES=2
  SPEED_CTX=4096 LAYER_CTX=4096 AGAIN_CTX=4096 SIZE_CTX=4096 NOW_CTX=4096 REPEAT_CTX=4096 REPEATS=20
  RUNS=(--runs 3 --warm 1) BLOCK_RUNS=(--runs 3 --warm 1) OLLAMA=(--kv f16 --warm 1)
  STEP_RUNS=(--runs 3 --warm 1 --by-kernel 1 --sustained 1)
fi

step() { print "\n== $(date '+%H:%M:%S') $*"; }
# about TIME: what a long step takes at full size.
about() { [ $QUICK -eq 1 ] || print -n " (about $1)"; }
# log NAME cmd...: the output of a command goes to a new file $OUT/NAME, and to the screen.
log() {
  local name=$1; shift
  if [ -e "$OUT/$name" ]; then echo "$OUT/$name exists, and results are never overwritten" >&2; exit 1; fi
  "$@" 2>&1 | tee "$OUT/$name"
}
# more NAME cmd...: the same for a step that can continue; its log grows.
more() {
  local name=$1; shift
  retry "$@" 2>&1 | tee -a "$OUT/$name"
}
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
# Timings: the display stays on, so the Mac stays fully awake.
timed() { /usr/bin/caffeinate -d "$@"; }

print "results go to $OUT"

# ---- 1. build and tests ---------------------------------------------------------
step "build"
{
  cmake -B build -DMETAL_CPP_DIR="$METAL_CPP" -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j
} > build/reproduce_build.log 2>&1 || { tail -30 build/reproduce_build.log >&2; exit 1; }
grep -E "warning|error" build/reproduce_build.log || true
if part tests; then
  step "tests"
  log tests.txt ./build/rescuekv_tests | grep -E "^\[ *FAIL|tests,"
  # Without the last two variables a shader fault goes to the system log only,
  # and the tests go on. RESOURCE_USAGE=0 leaves out one check with which macOS
  # 27.0 computes wrong results now and then (DECISIONS.md, D30).
  VALIDATE=(MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_RESOURCE_USAGE=0
            MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1)
  step "tests under $VALIDATE"
  log tests_validation.txt env $VALIDATE ./build/rescuekv_tests |
    grep -E "^\[ *FAIL|tests,|[Vv]alidation|[Ii]nvalid"
fi

# ---- 2. text -----------------------------------------------------------------------
step "text"
MANWIDTH=80 man zshall 2>/dev/null | col -b > build/zshall.txt
sha=$(shasum -a 256 build/zshall.txt | cut -d' ' -f1)
if [ "$sha" != "$ZSHALL_SHA" ]; then
  print "warning: build/zshall.txt has sha256 $sha, not $ZSHALL_SHA; quality numbers will differ slightly"
fi
TEXT=build/zshall.txt

# ---- 3. phase 4 probe --------------------------------------------------------------
if part probe; then
  step "probe: quantizer statistics on $STATS_TOKENS tokens"
  log probe_stats.log ./build/rescuekv_probe stats --model "$MODEL" --text $TEXT --tokens $STATS_TOKENS --out "$OUT"
  step "probe: fake-quantized perplexity on $PPL_TOKENS tokens"
  probe_ppl() {
    log $1.log ./build/rescuekv_probe ppl --model "$MODEL" --text $TEXT --tokens $PPL_TOKENS --chunk 32 --out "$OUT" --name $1 --profiles $2
  }
  probe_ppl probe_ppl fp16,k3-v3-norot-l2-2.5,k3-v3-rot-l2-2.5,k4-v3-rot-l2-2.5,k8-v3-rot-l2-2.5
  probe_ppl probe_ppl_k4 fp16,k4-v3-rot-none,k4-v3-rot-l2-5,k4-v3-rot-l2-2.5-ctrk,k4lm-v3-rot-l2-2.5
  probe_ppl probe_ppl_ctr fp16,k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-none-ctrk,k3lm-v3-rot-l2-2.5-ctrk,k4-v3-rot-none-ctrk
fi

# ---- 4. phase 7 quality ------------------------------------------------------------
# Ablations A1-A6 as the design defines them (no centering), the chosen
# profile, and centered versions of A3, A5 and A6.
PASS1=k3-v3-norot-none,k3-v3-norot-l2-2.5,k3-v3-rot-none,k3-v3-rot-l2-2.5,k3-v3-rot-norm-2.5,k3-v3-rot-rand-2.5
PASS1=$PASS1,k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-none-ctrk,k3-v3-rot-norm-2.5-ctrk,k3-v3-rot-rand-2.5-ctrk
# A7-A9 with the best rule of pass 1 (L2), with and without centering.
PASS2=k4-v3-rot-l2-2,k3-v3-rot-l2-5,k3-v3-rot-l2-10,k3-v3-rot-l2-5-int8
PASS2=$PASS2,k4-v3-rot-l2-2-ctrk,k3-v3-rot-l2-5-ctrk,k3-v3-rot-l2-10-ctrk,k3-v3-rot-l2-5-int8-ctrk
if part quality; then
  step "perplexity, top-1 agreement and KL: ablations A1-A6"
  more eval_ppl.log ./build/rescuekv_eval ppl --model "$MODEL" --text $TEXT --tokens $PPL_TOKENS --chunk 32 --group 5 \
    --profiles $PASS1 --out "$OUT" --name eval_ppl
  step "perplexity, top-1 agreement and KL: ablations A7-A9"
  more eval_ppl_pass2.log ./build/rescuekv_eval ppl --model "$MODEL" --text $TEXT --tokens $PPL_TOKENS --chunk 32 --group 4 \
    --profiles $PASS2 --out "$OUT" --name eval_ppl_pass2
fi
if part tasks; then
  step "long-context tasks, $SAMPLES samples per cell"
  more eval_tasks.log ./build/rescuekv_eval tasks --model "$MODEL" --text $TEXT --ctx $TASK_CTX --samples $SAMPLES --seed 1 \
    --profiles k3-v3-rot-l2-2.5-ctrk --out "$OUT/eval_tasks.csv"
  ./build/rescuekv_eval summary --in "$OUT/eval_tasks.csv" --out "$OUT/eval_tasks_summary.csv" > /dev/null
fi

# ---- 5. phase 8 speed ----------------------------------------------------------------
# Phase 8 timed the per-token decode kernel of phase 6. A profile ending in
# @tok still decodes with it.
if part speed; then
  step "cache sizes"
  log sizes.log ./build/rescuekv_kernels sizes --model "$MODEL" --ctx $SIZE_CTX --out "$OUT/sizes.csv"
  P8_ATTN=k3-v3-rot-l2-2.5-ctrk@tok,k3-v3-rot-l2-5-ctrk@tok,k3-v3-rot-l2-10-ctrk@tok,k3-v3-rot-l2-5-int8-ctrk@tok
  step "kernel timings, 4K-64K"
  log kernels_attn.log timed ./build/rescuekv_kernels attn --ctx $SPEED_CTX $RUNS --profiles $P8_ATTN --out "$OUT/kernels_attn.csv"
  step "decode attention over all 36 layers, 16K-64K, then 16K again$(about "30 minutes")"
  log kernels_attn_36layers.log timed ./build/rescuekv_kernels attn --layers 36 --ctx $LAYER_CTX $RUNS --chunk 1 \
    --profiles k3-v3-rot-l2-2.5-ctrk@tok,k3-v3-rot-l2-5-int8-ctrk@tok --out "$OUT/kernels_attn_36layers.csv"
  log kernels_attn_36layers_16k_again.log timed ./build/rescuekv_kernels attn --layers 36 --ctx $AGAIN_CTX $RUNS --chunk 1 \
    --profiles k3-v3-rot-l2-2.5-ctrk@tok --out "$OUT/kernels_attn_36layers_16k_again.csv"
  step "whole decode and prefill steps, 4K-64K$(about "an hour")"
  log e2e.log timed ./build/rescuekv_kernels e2e --model "$MODEL" --text $TEXT --ctx $SPEED_CTX $RUNS \
    --profiles k3-v3-rot-l2-2.5-ctrk@tok,k3-v3-rot-l2-5-int8-ctrk@tok --out "$OUT/e2e.csv"
fi
if part ollama; then
  step "Ollama reference (f16, q8_0, q4_0 KV cache)"
  log ollama_ref.log timed scripts/ollama_ref.sh --tag $TAG --gguf "$MODEL" --ctx "${SPEED_CTX//,/ }" $OLLAMA \
    --out "$OUT/ollama_ref.csv"
fi

# ---- 6. after phase 8: decode a block at a time ------------------------------------------
# The block decode kernel (@block) against the per-token kernel (@tok).
D=k3-v3-rot-l2-5-int8-ctrk
if part speed; then
  step "decode kernels, one layer, 4K-64K"
  log kernels_attn_block.log timed ./build/rescuekv_kernels attn --ctx $SPEED_CTX --chunk 1 $BLOCK_RUNS \
    --profiles $D@block,$D@tok,k3-v3-rot-l2-2.5-ctrk@block,k3-v3-rot-l2-2.5-ctrk@tok --out "$OUT/kernels_attn_block.csv"
  step "decode kernels over all 36 layers, 16K-64K$(about "30 minutes")"
  log kernels_attn_block_36layers.log timed ./build/rescuekv_kernels attn --layers 36 --ctx $LAYER_CTX $RUNS --chunk 1 \
    --profiles $D@block,$D@tok --out "$OUT/kernels_attn_block_36layers.csv"
  step "whole decode and prefill steps with both decode kernels, 4K-64K$(about "an hour")"
  log e2e_block.log timed ./build/rescuekv_kernels e2e --model "$MODEL" --text $TEXT --ctx $SPEED_CTX $RUNS \
    --profiles $D@block,$D@tok,k3-v3-rot-l2-2.5-ctrk@block --out "$OUT/e2e_block.csv"
fi

# ---- 7. the kernels in use now ------------------------------------------------------------
if part speed; then
  step "attention, one layer, 512-64K"
  log attention_1layer.log timed ./build/rescuekv_kernels attn --ctx $NOW_CTX --chunk 1,32,512 $RUNS \
    --profiles $D,$D@block,$D@tok,k3-v3-rot-l2-2.5-ctrk,k3-v3-rot-none-ctrk --out "$OUT/attention_1layer.csv"
  step "whole steps, time per kernel, clock and energy, 4K-64K$(about "40 minutes")"
  log steps.log timed ./build/rescuekv_kernels e2e --model "$MODEL" --text $TEXT --ctx $SPEED_CTX $STEP_RUNS \
    --profiles $D,$D@block --out "$OUT/steps.csv"
  step "the same step again and again, bit by bit"
  log repeat.log ./build/rescuekv_kernels repeat --ctx $REPEAT_CTX --chunk 1 --runs $REPEATS \
    --profiles $D,$D@block,$D@tok,k3-v3-rot-l2-2.5-ctrk --out "$OUT/repeat.csv"
fi
step "done; raw results are in $OUT"
