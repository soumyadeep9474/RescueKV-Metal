#!/bin/zsh
# Prints the tables of README.md as Markdown, from the CSV files in results/.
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
  print "\n### Perplexity, top-1 agreement and KL divergence against FP16 (32,767 tokens scored)\n"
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
  # The reference (an FP16 cache of 64 tokens, same rounds) does all the work
  # outside attention; a row minus the reference is attention in the model.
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
