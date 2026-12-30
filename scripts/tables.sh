#!/bin/zsh
# Prints the tables of README.md as Markdown, from the CSV files in results/ or
# in the folder of one run of scripts/reproduce.sh.
#
#   scripts/tables.sh [results_dir]
#
# A table whose CSV is missing or has no rows yet is skipped. Rows repeated
# by a resumed run count once (the last one).
set -euo pipefail
R=${1:-results}
# CSV rows without the '#' comments and the header line.
rows() { { grep -v '^#' "$R/$1" || true; } | tail -n +2; }
have() { [ -s "$R/$1" ] && [ -n "$(rows "$1")" ]; }

# ---- cache size --------------------------------------------------------------------
if have sizes.csv; then
  print "\n### Cache size (allocated bytes, whole model)\n"
  rows sizes.csv | awk -F, '
    { key = $2; if (!(key in seen)) { seen[key] = 1; order[++n] = key }
      ctx[$3] = 1; mb[key, $3] = $4 / 1e6; ratio[key, $3] = $5; spec[key] = $6 }
    END {
      m = 0; for (c in ctx) cs[++m] = c + 0
      for (i = 1; i <= m; i++) for (j = i + 1; j <= m; j++) if (cs[j] < cs[i]) { t = cs[i]; cs[i] = cs[j]; cs[j] = t }
      printf "| cache | formula |"; for (i = 1; i <= m; i++) printf " %dK |", cs[i] / 1024; print ""
      printf "|---|---:|"; for (i = 1; i <= m; i++) printf "---:|"; print ""
      for (k = 1; k <= n; k++) {
        key = order[k]
        printf "| %s | %s |", key, (key == "fp16" ? "1" : sprintf("%.2f×", spec[key]))
        for (i = 1; i <= m; i++) printf " %.2f× (%.0f MB) |", ratio[key, cs[i]], mb[key, cs[i]]
        print ""
      }
    }'
fi

# ---- perplexity, top-1 agreement, KL ---------------------------------------------------
if have eval_ppl.csv; then
  scored=$(rows eval_ppl.csv | awk -F, 'NR == 1 { n = $3; while (n ~ /[0-9][0-9][0-9][0-9]/) sub(/[0-9][0-9][0-9](,|$)/, ",&", n); print n }')
  print "\n### Perplexity, top-1 agreement and KL divergence against FP16 ($scored tokens scored)\n"
  { rows eval_ppl.csv; if have eval_ppl_pass2.csv; then rows eval_ppl_pass2.csv; fi } | awk -F, '
    BEGIN {
      id["fp16"] = "A0"; id["k3-v3-norot-none"] = "A1"; id["k3-v3-norot-l2-2.5"] = "A2"
      id["k3-v3-rot-none"] = "A3"; id["k3-v3-rot-l2-2.5"] = "A4"; id["k3-v3-rot-norm-2.5"] = "A5"
      id["k3-v3-rot-rand-2.5"] = "A6"; id["k4-v3-rot-l2-2"] = "A7"; id["k3-v3-rot-l2-5"] = "A8"
      id["k3-v3-rot-l2-10"] = "A8"; id["k3-v3-rot-l2-5-int8"] = "A9"
    }
    { s = $1; base = s; c = ""
      if (s ~ /-ctrk$/) { base = substr(s, 1, length(s) - 5); c = "c" }
      if (!(s in row)) order[++n] = s
      row[s] = $0; tag[s] = (base in id) ? id[base] c : "-"
      key[s] = ((base in id) ? id[base] : "Z") (c == "" ? "0" : "1") "|" s }
    END {
      print "| ID | profile | perplexity | vs FP16 | top-1 agree | mean KL | p99 KL | K / V rescued | overflow | size vs FP16 |"
      print "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
      # Sort by ID, then by spec.
      for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++)
        if (key[order[j]] < key[order[i]]) { t = order[i]; order[i] = order[j]; order[j] = t }
      for (i = 1; i <= n; i++) {
        split(row[order[i]], f, ",")
        if (f[1] == "fp16")
          printf "| %s | FP16 | %.4f | | | | | | | 1 |\n", tag[f[1]], f[4]
        else
          printf "| %s | %s | %.4f | %+.2f%% | %.2f%% | %.4f | %.4f | %.2f%% / %.2f%% | %d | %.2f× |\n",
                 tag[f[1]], f[2], f[4], f[5], f[6], f[7], f[8], f[10], f[11], f[12] + f[13], f[15]
      }
    }'
fi

# ---- long-context tasks -----------------------------------------------------------------
if have eval_tasks_summary.csv; then
  print "\n### Long-context retrieval, FP16 against RescueKV on the same samples\n"
  print "| context | task | profile | paired samples | FP16 | RescueKV | difference | FP16 right, RescueKV wrong | RescueKV right, FP16 wrong | McNemar p | within 3 points |"
  print "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
  rows eval_tasks_summary.csv | awk -F, '{ printf "| %dK | %s | %s | %d | %.1f%% | %.1f%% | %+.1f | %d | %d | %.3f | %s |\n",
    $1 / 1024, $2, $3, $4, $7, $8, $9, $10, $11, $12, $13 }'
fi

# ---- kernels -----------------------------------------------------------------------------
# The decode rows (chunk 1) of a one-layer kernels_attn*.csv file.
decode_table() {
  print "| context | cache | ms | p10–p90 ms | MB read | GB/s | % of 153 GB/s | allocated MB | speedup vs FP16 |"
  print "|---:|---|---:|---:|---:|---:|---:|---:|---:|"
  rows $1 | awk -F, '$4 == 1 && $5 == "forward" {
      k = $3 SUBSEP $2; if (!(k in row)) order[++n] = k; row[k] = $0
      if ($1 == "fp16") fp[$3] = $6 }
    END {
      for (i = 1; i <= n; i++) {
        split(row[order[i]], f, ",")
        printf "| %dK | %s | %.3f | %.3f–%.3f | %.1f | %.1f | %.0f%% | %.1f | %s |\n", f[3] / 1024, f[2], f[6], f[7], f[8],
               f[10] / 1e6, f[11], f[12], f[13] / 1e6, (f[1] == "fp16" ? "1" : sprintf("%.2f×", fp[f[3]] / f[6]))
      }
    }'
}
# The decode rows of 36-layer kernels_attn*.csv files, one run per file.
layers36_table() {
  print "| run | context | cache | ms | p10–p90 ms | GB/s | speedup vs FP16 |"
  print "|---|---:|---|---:|---:|---:|---:|"
  for f in "$@"; do
    have $f || continue
    rows $f | awk -F, -v run=${${f%.csv}#kernels_attn_} '$4 == 1 && $5 == "forward" {
        k = $3 SUBSEP $2; if (!(k in row)) order[++n] = k; row[k] = $0
        if ($1 == "fp16") fp[$3] = $6 }
      END {
        for (i = 1; i <= n; i++) {
          split(row[order[i]], f, ",")
          printf "| %s | %dK | %s | %.2f | %.2f–%.2f | %.1f | %s |\n", run, f[3] / 1024, f[2], f[6], f[7], f[8], f[11],
                 (f[1] == "fp16" ? "1" : sprintf("%.2f×", fp[f[3]] / f[6]))
        }
      }'
  done
}
if have kernels_attn.csv; then
  print "\n### Decode attention kernel, one layer (GPU time of append + attention; median)\n"
  decode_table kernels_attn.csv
  print "\n### Prefill chunk, one layer (append + attention + seal; median ms)\n"
  print "| context | chunk | cache | ms | RescueKV / FP16 time |"
  print "|---:|---:|---|---:|---:|"
  rows kernels_attn.csv | awk -F, '$4 > 1 && $5 == "forward" {
      k = $3 SUBSEP $4 SUBSEP $2; if (!(k in row)) order[++n] = k; row[k] = $0
      if ($1 == "fp16") fp[$3, $4] = $6 }
    END {
      for (i = 1; i <= n; i++) {
        split(row[order[i]], f, ",")
        printf "| %dK | %d | %s | %.3f | %s |\n", f[3] / 1024, f[4], f[2], f[6],
               (f[1] == "fp16" ? "1" : sprintf("%.2f", f[6] / fp[f[3], f[4]]))
      }
    }'
  print "\n### Seal, one layer (its own command buffer; median ms)\n"
  print "| context | profile | 512-token chunk (16 blocks per head) | share of that forward | decode step that completes a block |"
  print "|---:|---|---:|---:|---:|"
  rows kernels_attn.csv | awk -F, '
    $5 == "forward" && $4 == 512 { fwd[$3, $2] = $6 }
    $5 == "seal" { k = $3 SUBSEP $2; if (!(k in seen)) { seen[k] = 1; order[++n] = k }
                   if ($4 == 512) s512[k] = $6; else s1[k] = $6 }
    END {
      for (i = 1; i <= n; i++) {
        split(order[i], f, SUBSEP)
        printf "| %dK | %s | %.4f | %.1f%% | %.4f |\n", f[1] / 1024, f[2], s512[order[i]],
               100 * s512[order[i]] / fwd[f[1], f[2]], s1[order[i]]
      }
    }'
fi
if have kernels_attn_36layers.csv; then
  print "\n### Decode attention, all 36 layers in one command buffer (median ms)\n"
  layers36_table kernels_attn_36layers.csv kernels_attn_36layers_16k_again.csv
fi

# ---- whole steps ---------------------------------------------------------------------------
# The tables of one e2e*.csv file; $2 is added to the headings.
e2e_tables() {
  print "\n### Whole Qwen3 steps$2 (all 36 layers and the logits; median GPU time)\n"
  print "| context | step | cache | ms | tokens/s | GB/s | % of 153 GB/s | speedup vs FP16 | ceiling (equal bandwidth) |"
  print "|---:|---|---|---:|---:|---:|---:|---:|---:|"
  rows $1 | awk -F, '{ k = $3 SUBSEP $4 SUBSEP $2; if (!(k in row)) order[++n] = k; row[k] = $0 }
    END {
      for (i = 1; i <= n; i++) {
        split(row[order[i]], f, ",")
        dec = f[4] == "decode"
        ref = f[2] == "fp16-ref64"
        printf "| %dK | %s | %s | %.2f | %.1f | %s | %s | %s | %s |\n", f[3] / 1024, f[4], f[2], f[5], f[9],
               (dec ? sprintf("%.1f", f[11]) : ""), (dec ? sprintf("%.0f%%", f[12]) : ""),
               (ref ? "reference" : f[1] == "fp16" ? "1" : sprintf("%.2f×", f[15])),
               ((dec && f[1] != "fp16") ? sprintf("%.2f×", f[16]) : "")
      }
    }'
  inside_table $1 "$2"
}
# The reference (an FP16 cache of 64 tokens, same rounds) does all the work
# outside attention; a row minus the reference is attention in the model.
inside_table() {
  if rows $1 | grep -q ',fp16-ref64,'; then
    print "\n### Attention inside the model$2 (step time minus the 64-token reference; median ms)\n"
    print "| context | step | reference | cache | attention | FP16 attention / this |"
    print "|---:|---|---:|---|---:|---:|"
    rows $1 | awk -F, '{ k = $3 SUBSEP $4 SUBSEP $2; if (!(k in row)) order[++n] = k; row[k] = $0
        if ($2 == "fp16-ref64") ref[$3, $4] = $5; else if ($1 == "fp16") fp[$3, $4] = $5 }
      END {
        for (i = 1; i <= n; i++) {
          split(row[order[i]], f, ",")
          if (f[2] == "fp16-ref64" || !((f[3], f[4]) in ref)) continue
          a = f[5] - ref[f[3], f[4]]; b = fp[f[3], f[4]] - ref[f[3], f[4]]
          printf "| %dK | %s | %.2f | %s | %.2f | %s |\n", f[3] / 1024, f[4], ref[f[3], f[4]], f[2], a,
                 (f[1] == "fp16" ? "1" : (a > 0 ? sprintf("%.2f×", b / a) : ""))
        }
      }'
  fi
}
if have e2e.csv; then e2e_tables e2e.csv ""; fi

# ---- Ollama -------------------------------------------------------------------------------
if have ollama_ref.csv; then
  print "\n### Ollama on the same GGUF (flash attention on; decode: median over cached-prompt requests)\n"
  print "| context | KV cache | prefill tokens/s | decode tokens/s | decode requests |"
  print "|---:|---|---:|---:|---:|"
  rows ollama_ref.csv | awk -F, '
    { k = $2 SUBSEP $1; if (!(k in seen)) { seen[k] = 1; order[++n] = k }
      if ($3 == 0) pre[k] = $6; else { cnt[k]++; dec[k, cnt[k]] = $9 } }
    END {
      for (i = 1; i <= n; i++) {
        k = order[i]; split(k, f, SUBSEP); m = cnt[k]
        for (a = 1; a <= m; a++) for (b = a + 1; b <= m; b++) if (dec[k, b] < dec[k, a]) { t = dec[k, a]; dec[k, a] = dec[k, b]; dec[k, b] = t }
        med = m ? (m % 2 ? dec[k, (m + 1) / 2] : (dec[k, m / 2] + dec[k, m / 2 + 1]) / 2) : 0
        printf "| %dK | %s | %.1f | %.1f | %d |\n", f[1] / 1024, f[2], pre[k], med, m
      }
    }'
fi

# ---- after phase 8: decode a block at a time ----------------------------------------------
# Profiles ending in @tok decode with the per-token kernel of phase 6, the
# others with the block kernel.
if have kernels_attn_block.csv; then
  print "\n### After phase 8: decode attention kernels, one layer (GPU time of append + attention; median)\n"
  decode_table kernels_attn_block.csv
fi
if have kernels_attn_block_36layers.csv; then
  print "\n### After phase 8: decode attention, all 36 layers in one command buffer (median ms)\n"
  layers36_table kernels_attn_block_36layers.csv
fi
if have e2e_block.csv; then e2e_tables e2e_block.csv " after phase 8"; fi

# ---- the kernels in use now (D25 to D29) ---------------------------------------------------
# A profile without a suffix decodes with the integer kernel, one ending in
# @block or @tok with an earlier one. The files lie in results/speed/ and
# results/matmul/, or in the folder of a run of scripts/reproduce.sh.
now() { if [ -s "$R/speed/$1" ]; then print "speed/$1"; else print "$1"; fi; }
# paired_table FILE "COLUMN=VALUE ..." DIGITS: a line per context length and a
# column per cache, from the rows with these values. A cell is the median in
# ms, then how many times as long FP16 took in the same rounds, with a 95%
# interval.
paired_table() {
  grep -v '^#' "$R/$1" | awk -F, -v want="$2" -v digits=$3 '
    NR == 1 { for (i = 1; i <= NF; i++) at[$i] = i
              n = split(want, w, " "); for (i = 1; i <= n; i++) { split(w[i], p, "="); need[at[p[1]]] = p[2] }
              next }
    { for (c in need) if ($c != need[c]) next
      ctx = $at["ctx"]; name = $at["profile"]
      if (!(ctx in seen_ctx)) { seen_ctx[ctx] = 1; ctxs[++m] = ctx }
      if (!(name in seen)) { seen[name] = 1; names[++k] = name }
      cell[ctx, name] = sprintf("%." digits "f", $at["median_ms"])
      if (name !~ /^fp16/) cell[ctx, name] = cell[ctx, name] sprintf(" (%.2f× [%.2f, %.2f])", $at["paired_speedup"], $at["paired_lo"], $at["paired_hi"]) }
    END {
      printf "| context |"; for (j = 1; j <= k; j++) printf " %s |", names[j]; print ""
      printf "|---:|"; for (j = 1; j <= k; j++) printf "---:|"; print ""
      for (i = 1; i <= m; i++) {
        printf "| %s |", (ctxs[i] < 1024 ? ctxs[i] : ctxs[i] / 1024 "K")
        for (j = 1; j <= k; j++) printf " %s |", ((ctxs[i], names[j]) in cell ? cell[ctxs[i], names[j]] : "not run")
        print ""
      }
    }'
}
# sustained_table FILE FIRST LAST: medians over the rounds FIRST to LAST
# (counted from 0; a negative number counts from the end, -1 is the last).
sustained_table() {
  print "| context | step | cache | ms per token | tokens/s | mJ per token | GPU clock, MHz | FP16 time / this | FP16 energy / this |"
  print "|---:|---|---|---:|---:|---:|---:|---:|---:|"
  rows $1 | awk -F, -v first=$2 -v last=$3 '
    function median(name, cnt,   a, b, t, v) {
      for (a = 1; a <= cnt; a++) v[a] = val[name, a]
      for (a = 1; a <= cnt; a++) for (b = a + 1; b <= cnt; b++) if (v[b] < v[a]) { t = v[a]; v[a] = v[b]; v[b] = t }
      return cnt % 2 ? v[(cnt + 1) / 2] : (v[cnt / 2] + v[cnt / 2 + 1]) / 2 }
    { line[NR] = $0; k = $1 SUBSEP $2; if ($4 + 1 > rounds[k]) rounds[k] = $4 + 1 }
    END {
      for (i = 1; i <= NR; i++) {
        split(line[i], f, ","); r = rounds[f[1], f[2]]
        lo = first < 0 ? r + first : first; hi = last < 0 ? r + last : last
        if (f[4] < lo || f[4] > hi) continue
        k = f[1] SUBSEP f[2] SUBSEP f[3]
        if (!(k in cnt)) order[++n] = k
        c = ++cnt[k]; val[k "ms", c] = f[8]; val[k "mj", c] = f[11]; val[k "mhz", c] = f[10]
      }
      for (i = 1; i <= n; i++) {
        k = order[i]; split(k, f, SUBSEP); b = f[1] SUBSEP f[2] SUBSEP "fp16"
        ms = median(k "ms", cnt[k]); mj = median(k "mj", cnt[k])
        printf "| %dK | %s | %s | %.4g | %.1f | %.4g | %.0f | %s | %s |\n", f[1] / 1024, f[2], f[3], ms, 1000 / ms, mj, median(k "mhz", cnt[k]),
               (f[3] ~ /^fp16/ ? "" : sprintf("%.2f×", median(b "ms", cnt[b]) / ms)), (f[3] ~ /^fp16/ ? "" : sprintf("%.2f×", median(b "mj", cnt[b]) / mj))
      }
    }'
}
# kernel_table FILE CTX STEP: the GPU time of every kernel of a step, a column
# per cache; kernels below 0.5% of the step are added up.
kernel_table() {
  rows $1 | awk -F, -v ctx=$2 -v step=$3 '
    $3 == ctx && $4 == step {
      if (!($2 in seen)) { seen[$2] = 1; names[++k] = $2 }
      ms[$5, $2] = $7; sum[$2] += $7; if ($7 > top[$5]) top[$5] = $7
      if (!($5 in known)) { known[$5] = 1; kernels[++n] = $5 } }
    END {
      if (n == 0) exit
      for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (top[kernels[j]] > top[kernels[i]]) { t = kernels[i]; kernels[i] = kernels[j]; kernels[j] = t }
      printf "| kernel |"; for (j = 1; j <= k; j++) printf " %s |", names[j]; print ""
      printf "|---|"; for (j = 1; j <= k; j++) printf "---:|"; print ""
      for (i = 1; i <= n; i++) {
        if (top[kernels[i]] < 0.005 * sum[names[1]]) { for (j = 1; j <= k; j++) rest[j] += ms[kernels[i], names[j]]; continue }
        printf "| `%s` |", kernels[i]; for (j = 1; j <= k; j++) printf " %s |", ((kernels[i], names[j]) in ms ? sprintf("%.2f", ms[kernels[i], names[j]]) : ""); print ""
      }
      printf "| all others |"; for (j = 1; j <= k; j++) printf " %.2f |", rest[j]; print ""
      printf "| **sum** |"; for (j = 1; j <= k; j++) printf " %.2f |", sum[names[j]]; print ""
    }'
}

for size in 4b 8b; do
  B=matmul/products_before_$size.csv A=matmul/products_after_$size.csv
  have $B && have $A || continue
  print "\n### Matrix products of one layer, Qwen3-${size:u} (sum of the seven matrices, median ms)\n"
  print "| tokens | before | after | | TFLOPS before | TFLOPS after |"
  print "|---:|---:|---:|---:|---:|---:|"
  { rows $B | sed 's/^/b,/'; rows $A | sed 's/^/a,/' } | awk -F, '
    { if (!($6 in seen)) { seen[$6] = 1; t[++n] = $6 }
      ms[$1, $6] += $7; f = 2 * $4 * $5 * $6 / $7 / 1e9; if (!(($1, $6) in lo) || f < lo[$1, $6]) lo[$1, $6] = f; if (f > hi[$1, $6]) hi[$1, $6] = f }
    END { for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (t[j] < t[i]) { x = t[i]; t[i] = t[j]; t[j] = x }
          for (i = 1; i <= n; i++) printf "| %d | %.3f | %.3f | %.2f× | %.1f–%.1f | %.1f–%.1f |\n", t[i], ms["b", t[i]], ms["a", t[i]],
                                          ms["b", t[i]] / ms["a", t[i]], lo["b", t[i]], hi["b", t[i]], lo["a", t[i]], hi["a", t[i]] }'
done
F=$(now attention_1layer.csv)
if have $F; then
  print "\n### Decode attention, one layer (append + attention)\n"
  paired_table $F "chunk=1 what=forward" 4
  for chunk in 32 512; do
    print "\n### Prefill attention, one layer, chunks of $chunk tokens (append + attention + seal)\n"
    paired_table $F "chunk=$chunk what=forward" 3
  done
fi
# The programs of phase 8 and of now in turn, one length at a time.
if have speed/one_layer_cool/new_32768.csv; then
  for chunk in 1 512; do
    [ $chunk = 1 ] && what="Decode attention" || what="Prefill attention, chunks of $chunk tokens"
    print "\n### $what, one layer, from a cool machine: phase 8 and now (median ms)\n"
    print "| context | FP16, phase 8 | FP16, now | RescueKV, phase 8 | RescueKV, now | speedup, phase 8 | speedup, now |"
    print "|---:|---:|---:|---:|---:|---:|---:|"
    for ctx in 4096 8192 16384 32768 65536; do
      { rows speed/one_layer_cool/old_$ctx.csv | sed 's/^/old,/'; rows speed/one_layer_cool/new_$ctx.csv | sed 's/^/new,/' } | awk -F, -v chunk=$chunk '
        $5 == chunk && $6 == "forward" && ($3 == "fp16" || $3 == "k3-v3-rot-l2-5-int8-ctrk") { ms[$1, $2] = $7; ctx = $4; if ($1 == "new" && $2 != "fp16") pair = sprintf("%.2f× [%.2f, %.2f]", $20, $21, $22) }
        END { d = chunk == 1 ? 4 : 2
              printf "| %dK | %.*f | %.*f | %.*f | %.*f | %.2f× | %s |\n", ctx / 1024, d, ms["old", "fp16"], d, ms["new", "fp16"], d, ms["old", "rescuekv"], d, ms["new", "rescuekv"],
                     ms["old", "fp16"] / ms["old", "rescuekv"], pair }'
    done
  done
fi
F=$(now heat_36layers.csv)
if have $F; then
  print "\n### Decode attention, all 36 layers in one command buffer, after a pause\n"
  paired_table $F "chunk=1 what=forward" 2
  G=${F%.csv}_sustained.csv
  print "\n### The same without a break: the first 3 rounds\n"
  sustained_table $G 0 2
  print "\n### The same without a break: the last 10 rounds\n"
  sustained_table $G -10 -1
fi
for name in steps steps_4b steps_8b; do
  F=$(now $name.csv)
  have $F || continue
  for s in decode prefill; do
    print "\n### Whole steps, $name, $s (all layers and the logits)\n"
    paired_table $F step=$s 2
  done
  inside_table $F ", $name"
  G=${F%.csv}_sustained.csv
  if have $G; then
    print "\n### Steps without a break, $name (medians over the rounds)\n"
    sustained_table $G 0 -1
  fi
  G=${F%.csv}_kernels.csv
  if have $G; then
    for s in decode prefill; do
      print "\n### Time per kernel at 32K, $name, $s (ms; each kernel in a pass of its own)\n"
      kernel_table $G 32768 $s
    done
  fi
done

# ---- quality with intervals: rescuekv_eval compare and verdicts ------------------------
# A value of every text and profile of an intervals file, with its interval:
# columns $2 to $4, times $5, with $6 decimals. The sizes come from the CSV files of ppl
# next to it.
interval_table() {
  local ppl=("$R/${1:h}"/*.csv(N))
  { grep -h -v '^#' $ppl | awk -F, '$1 != "spec" && NF == 16 && $14 ~ /^[0-9]+$/ { print "size," $1 "," $15 }'; rows "$1" | sed 's/^/row,/' } |
    awk -F, -v a=$2 -v b=$3 -v c=$4 -v by=$5 -v d=$6 '
    $1 == "size" { size[$2] = $3; next }
    { if (!($2 in ts)) { ts[$2] = 1; text[++m] = $2 }
      if ($3 == "fp16") next
      if (!($3 in seen)) { seen[$3] = 1; spec[++n] = $3 }
      cell[$3, $2] = sprintf("%.*f [%.*f, %.*f]", d, $(a + 1) * by, d, $(b + 1) * by, d, $(c + 1) * by); sum[$3] += $(a + 1) * by; k[$3]++ }
    END {
      printf "| cache | size |"; for (j = 1; j <= m; j++) { t = text[j]; sub(/^ppl_/, "", t); printf " %s |", t }; print " mean |"
      printf "|---|---:|"; for (j = 1; j <= m; j++) printf "---:|"; print "---:|"
      for (i = 1; i <= n; i++) {
        s = spec[i]
        printf "| `%s` | %s |", s, (s in size) ? sprintf("%.2f×", size[s]) : ""
        for (j = 1; j <= m; j++) printf " %s |", cell[s, text[j]]
        if (k[s] == m) printf " %.*f |\n", d, sum[s] / m; else print " |"
      }
    }'
}
for P in $R/*intervals*.csv(N) $R/*/*intervals*.csv(N); do
  F=${P#$R/}
  have $F || continue
  tokens=$(rows $F | awk -F, 'NR == 1 { print $3 + 1 }')
  print "\n### KL(FP16 || cache), nats × 1000 with 95% intervals, $tokens tokens of each text ($F)\n"
  interval_table $F 8 9 10 1000 2
  print "\n### Change of the perplexity, % ($F)\n"
  interval_table $F 5 6 7 1 2
  print "\n### Top-1 agreement with FP16, % ($F)\n"
  interval_table $F 11 12 13 1 1
  base=$(sed -n 's/^# vs_base: against \([^;]*\);.*/\1/p' $P)
  if [ -n "$base" ]; then
    print "\n### KL minus that of $base, nats × 1000 ($F)\n"
    interval_table $F 17 18 19 1000 2
  fi
done
for P in $R/*verdicts*.csv(N) $R/*/*verdicts*.csv(N); do
  F=${P#$R/}
  have $F || continue
  print "\n### Questions with known answers ($F)\n"
  print "| part | context | task | questions | cache | FP16 | cache, right | difference, points | lost / gained | verdict | KL on the answers × 1000 |"
  print "|---|---:|---|---:|---|---:|---:|---:|---:|---|---:|"
  rows $F | awk -F, '{ printf "| %s | %dK | %s | %d | `%s` | %.1f%% | %.1f%% | %+.1f [%+.1f, %+.1f] | %g / %g | %s | %s |\n", $1, $2 / 1024, $3, $6, $4, $7, $8, $9, $10, $11, $12, $13, $15,
                             $20 > 0 ? sprintf("%.2f [%.2f, %.2f]", $20 * 1000, $21 * 1000, $22 * 1000) : "" }'
done
