#!/bin/zsh
# Outside reference for the speed tables: Ollama running the same GGUF at the
# same contexts, with its KV cache in f16, q8_0 and q4_0 and flash attention
# on. It starts its own server on 127.0.0.1:11500, so a server on the default
# port is not disturbed, and stops only the server it started (and that
# server's runners). It never pulls models, and OLLAMA_NOPRUNE=1 keeps the
# server from deleting anything in the model folder.
#
#   scripts/ollama_ref.sh [--tag qwen3:4b-instruct-2507-q4_K_M] [--gguf PATH]
#                         [--ctx "4096 8192 16384 32768 65536"] [--kv "f16 q8_0 q4_0"]
#                         [--warm 5] --out FILE.csv
#
# FILE.csv must be new: results are never overwritten.
#
# For each KV type and context N, the prompt is N tokens of zshall text
# (rescuekv_kernels prompt), sent raw (no chat template) with greedy decoding
# and 64 tokens to generate. The first request processes the whole prompt:
# its prompt_eval rate is the prefill reference. `warm` more identical
# requests find the prompt in Ollama's cache, so they measure decode at
# context N: eval_count / eval_duration. All durations are Ollama's own
# (nanoseconds, from the API response).
set -euo pipefail
cd "${0:A:h}/.."

TAG=qwen3:4b-instruct-2507-q4_K_M
GGUF=""
CTXS="4096 8192 16384 32768 65536"
KVS="f16 q8_0 q4_0"
WARM=5
OUT=""
PORT=11500
NPRED=64

while [ $# -gt 0 ]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --gguf) GGUF="$2"; shift 2 ;;
    --ctx) CTXS="$2"; shift 2 ;;
    --kv) KVS="$2"; shift 2 ;;
    --warm) WARM="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

[ -n "$OUT" ] || { echo "--out FILE.csv is required" >&2; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT exists, and results are never overwritten: give this run a new name" >&2; exit 1; }
command -v ollama >/dev/null || { echo "ollama is not installed" >&2; exit 1; }
command -v jq >/dev/null || { echo "jq is not installed" >&2; exit 1; }
[ -x build/rescuekv_kernels ] || { echo "build first: cmake --build build" >&2; exit 1; }
if curl -s --max-time 2 "http://127.0.0.1:$PORT/api/version" >/dev/null 2>&1; then
  echo "something already listens on port $PORT; stop it or pick another port" >&2
  exit 1
fi
if [ -z "$GGUF" ]; then
  # The file behind the tag, asked from the default server (read-only).
  GGUF=$(ollama show --modelfile "$TAG" | awk '/^FROM \//{print $2; exit}')
fi
[ -f "$GGUF" ] || { echo "cannot find the GGUF of $TAG (pass --gguf)" >&2; exit 1; }
[ -f build/zshall.txt ] || { MANWIDTH=80 man zshall 2>/dev/null | col -b > build/zshall.txt; }

mkdir -p "$(dirname "$OUT")"
TMP=$(mktemp -d -t ollama_ref)
for n in ${=CTXS}; do
  ./build/rescuekv_kernels prompt --model "$GGUF" --text build/zshall.txt --tokens "$n" --out "$TMP/prompt_$n.txt"
done
# Files by name and hash; their folders say nothing about the content.
id() { print -r -- "${1:t}, sha256 $(shasum -a 256 "$1" | cut -d' ' -f1)"; }

{
  echo "# scripts/ollama_ref.sh, $(date '+%Y-%m-%dT%H:%M:%S'), $(ollama --version 2>/dev/null | tail -1)"
  echo "# tag $TAG, file $(id "$GGUF")"
  echo "# text $(id build/zshall.txt)"
  echo "# server 127.0.0.1:$PORT with OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=<kv_type> OLLAMA_NOPRUNE=1"
  echo "# raw prompts of ctx tokens of build/zshall.txt, num_ctx = ctx + 256, temperature 0, num_predict $NPRED"
  echo "# request 0 processes the prompt (prefill); requests 1.. reuse the cached prompt (decode at ctx)"
  echo "# $(pmset -g ps | head -1)"
  echo "kv_type,ctx,request,prompt_eval_count,prompt_ms,prompt_tok_per_s,eval_count,eval_ms,eval_tok_per_s,load_ms"
} > "$OUT"

SERVER_PID=""
stop_server() {
  [ -n "$SERVER_PID" ] || return 0
  local kids
  kids=$(pgrep -P "$SERVER_PID" 2>/dev/null || true)
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  for k in ${=kids}; do kill "$k" 2>/dev/null || true; done
  SERVER_PID=""
}
trap 'stop_server; rm -rf "$TMP"' EXIT
trap 'exit 130' INT TERM

BODY=$TMP/request.json
for kv in ${=KVS}; do
  OLLAMA_HOST=127.0.0.1:$PORT OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=$kv OLLAMA_NOPRUNE=1 \
    ollama serve > "build/ollama_ref_$kv.log" 2>&1 &
  SERVER_PID=$!
  for i in $(seq 1 60); do
    curl -s --max-time 1 "http://127.0.0.1:$PORT/api/version" >/dev/null 2>&1 && break
    sleep 0.5
  done
  echo "kv $kv: server $SERVER_PID on port $PORT"
  for n in ${=CTXS}; do
    jq -n --rawfile p "$TMP/prompt_$n.txt" --arg m "$TAG" --argjson c $((n + 256)) --argjson np $NPRED \
      '{model:$m, prompt:$p, raw:true, stream:false, keep_alive:"10m",
        options:{num_ctx:$c, num_predict:$np, temperature:0, seed:1}}' > "$BODY"
    for r in $(seq 0 "$WARM"); do
      resp=$(curl -s --max-time 7200 "http://127.0.0.1:$PORT/api/generate" --data-binary "@$BODY")
      # print -r: zsh's echo would turn the \n escapes inside the JSON strings
      # into raw control characters, which jq rejects.
      if [ "$(print -r -- "$resp" | jq -r 'has("eval_count")')" != "true" ]; then
        echo "kv $kv ctx $n request $r failed: $(print -r -- "$resp" | head -c 300)" >&2
        continue
      fi
      row=$(print -r -- "$resp" | jq -r --arg kv "$kv" --argjson n "$n" --argjson r "$r" '
        [$kv, $n, $r, (.prompt_eval_count // 0), ((.prompt_eval_duration // 0) / 1e6),
         (if (.prompt_eval_duration // 0) > 0 then (.prompt_eval_count / (.prompt_eval_duration / 1e9)) else 0 end),
         .eval_count, (.eval_duration / 1e6), (.eval_count / (.eval_duration / 1e9)), ((.load_duration // 0) / 1e6)]
        | @csv' | tr -d '"')
      echo "$row" >> "$OUT"
      echo "  $row"
    done
  done
  stop_server
done
echo "wrote $OUT"
