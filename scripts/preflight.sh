#!/usr/bin/env bash
# Phase 0 preflight. Reads the system and compiles tiny test programs in a
# temporary folder. It installs nothing and never touches the Ollama folder
# except to open model files read-only.
#
# usage: scripts/preflight.sh [--metal-cpp DIR] [--tag OLLAMA_TAG]
# exit status 0 only when every item is present and a GGUF with
# general.architecture == qwen3 was found.

set -u
METAL_CPP_DIR=""
TAG_OVERRIDE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --metal-cpp) METAL_CPP_DIR="$2"; shift 2 ;;
    --tag) TAG_OVERRIDE="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT

ROWS=""
ALL_OK=1
row() { # item found detail action
  ROWS="${ROWS}$(printf '%-16s|%-7s|%-58s|%s' "$1" "$2" "$3" "$4")"$'\n'
  [ "$2" = "yes" ] || ALL_OK=0
}

echo "== System"
sw_vers | sed 's/^/  /'
echo "  arch: $(uname -m)   cpu: $(sysctl -n machdep.cpu.brand_string)   memory: $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"
system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset|Cores|Metal' | sed 's/^ */  /'
echo "  xcode: $(xcode-select -p 2>/dev/null)   $(xcodebuild -version 2>/dev/null | tr '\n' ' ')"
echo "  sdk:   $(xcrun --sdk macosx --show-sdk-version 2>/dev/null)"
echo "  git:   $(git --version 2>/dev/null)   brew: $(command -v brew || echo none)"

# ---- C++20 -----------------------------------------------------------------
printf '#include <bit>\n#include <concepts>\n#include <span>\nstatic_assert(std::popcount(7u)==3);\nint main(){}\n' > "$T/t.cpp"
if xcrun clang++ -std=c++20 "$T/t.cpp" -o "$T/t" 2> "$T/cxx.err"; then
  row "C++20 compiler" yes "$(xcrun clang++ --version | head -1)" "none"
else
  row "C++20 compiler" no "$(tail -1 "$T/cxx.err")" "comes with Xcode; do not install a second compiler"
fi

# ---- Metal compiler ----------------------------------------------------------
printf '#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]){a[i]=i;}\n' > "$T/t.metal"
MSL=""
for v in metal4.1 metal4.0 metal3.2; do
  if xcrun -sdk macosx metal -std=$v -c "$T/t.metal" -o "$T/t.air" 2> "$T/metal.err"; then MSL=$v; break; fi
done
if [ -n "$MSL" ]; then
  row "Metal compiler" yes "newest MSL that compiled: $MSL" "none"
else
  row "Metal compiler" no "$(tail -1 "$T/metal.err")" "xcodebuild -downloadComponent MetalToolchain"
fi

# ---- metal-cpp ---------------------------------------------------------------
# Candidates are directories that contain Metal/Metal.hpp. The newest
# LanguageVersion found in Metal/MTLLibrary.hpp wins.
best_ver=-1
if [ -z "$METAL_CPP_DIR" ]; then
  { mdfind -name Metal.hpp 2>/dev/null
    find /usr/local /opt/homebrew ~/Developer ~/Downloads ~/Documents -name Metal.hpp 2>/dev/null
  } | grep '/Metal/Metal.hpp$' | sort -u > "$T/mcpp"
  while IFS= read -r h; do
    d=$(dirname "$(dirname "$h")")
    lib="$d/Metal/MTLLibrary.hpp"
    [ -f "$lib" ] || continue
    v=$(grep -o 'LanguageVersion[0-9]_[0-9]' "$lib" | sed 's/LanguageVersion//; s/_//' | sort -n | tail -1)
    v=${v:-0}
    echo "  metal-cpp candidate: $d (newest LanguageVersion ${v:0:1}.${v:1})"
    if [ "$v" -gt "$best_ver" ]; then best_ver=$v; METAL_CPP_DIR=$d; fi
  done < "$T/mcpp"
fi
if [ -n "$METAL_CPP_DIR" ] && grep -q 'LanguageVersion4_0' "$METAL_CPP_DIR/Metal/MTLLibrary.hpp" 2>/dev/null; then
  row "metal-cpp" yes "$METAL_CPP_DIR" "pass -DMETAL_CPP_DIR=$METAL_CPP_DIR"
else
  row "metal-cpp" no "${METAL_CPP_DIR:-not found} (needs LanguageVersion4_0)" "clone Apple metal-cpp into third_party/metal-cpp"
fi

# ---- CMake -------------------------------------------------------------------
CMV=$(cmake --version 2>/dev/null | head -1 | awk '{print $3}')
if [ -n "$CMV" ] && [ "$(printf '%s\n3.24\n' "$CMV" | sort -V | head -1)" = "3.24" ]; then
  row "CMake" yes "$CMV" "none"
else
  row "CMake" no "${CMV:-not found}" "brew install cmake"
fi

# ---- GGUF metadata reader (tiny, compiled into the temp folder) --------------
cat > "$T/gguf_info.cpp" <<'EOF'
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
struct Rd {
  const uint8_t* p; size_t n; size_t o = 0; bool ok = true;
  template <class T> T get() { T v{}; if (o + sizeof(T) > n) { ok = false; return v; } std::memcpy(&v, p + o, sizeof(T)); o += sizeof(T); return v; }
  std::string str() { uint64_t l = get<uint64_t>(); if (!ok || l > n - o) { ok = false; return {}; } std::string s((const char*)p + o, l); o += l; return s; }
};
static const char* tname(uint32_t t) {
  switch (t) { case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1"; case 6: return "Q5_0";
    case 7: return "Q5_1"; case 8: return "Q8_0"; case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K";
    case 13: return "Q5_K"; case 14: return "Q6_K"; case 15: return "Q8_K"; case 30: return "BF16"; default: return "other"; }
}
// Keys and strings come from the file: a line break in one would forge a line
// of this output, and an escape sequence could drive the terminal.
static std::string clean(std::string s) {
  if (s.size() > 100) s = s.substr(0, 100) + "...";
  for (char& c : s) if ((unsigned char)c < 32 || c == 127) c = ' ';
  return s;
}
static void value(Rd& r, uint32_t ty, const std::string& key, bool print) {
  char buf[128] = {0};
  switch (ty) {
    case 0: std::snprintf(buf, sizeof buf, "%u", r.get<uint8_t>()); break;
    case 1: std::snprintf(buf, sizeof buf, "%d", r.get<int8_t>()); break;
    case 2: std::snprintf(buf, sizeof buf, "%u", r.get<uint16_t>()); break;
    case 3: std::snprintf(buf, sizeof buf, "%d", r.get<int16_t>()); break;
    case 4: std::snprintf(buf, sizeof buf, "%u", r.get<uint32_t>()); break;
    case 5: std::snprintf(buf, sizeof buf, "%d", r.get<int32_t>()); break;
    case 6: std::snprintf(buf, sizeof buf, "%g", r.get<float>()); break;
    case 7: std::snprintf(buf, sizeof buf, "%s", r.get<uint8_t>() ? "true" : "false"); break;
    case 10: std::snprintf(buf, sizeof buf, "%llu", (unsigned long long)r.get<uint64_t>()); break;
    case 11: std::snprintf(buf, sizeof buf, "%lld", (long long)r.get<int64_t>()); break;
    case 12: std::snprintf(buf, sizeof buf, "%g", r.get<double>()); break;
    case 8: { const std::string s = clean(r.str()); if (print) std::printf("%s = %s\n", key.c_str(), s.c_str()); return; }
    case 9: { uint32_t et = r.get<uint32_t>(); uint64_t cnt = r.get<uint64_t>();
              if (et == 9) { r.ok = false; return; }  // the engine refuses arrays of arrays too
              for (uint64_t i = 0; i < cnt && r.ok; ++i) value(r, et, key, false);
              if (print) std::printf("%s = [array of %llu, type %u]\n", key.c_str(), (unsigned long long)cnt, et); return; }
    default: r.ok = false; return;
  }
  if (print) std::printf("%s = %s\n", key.c_str(), buf);
}
int main(int argc, char** argv) {
  if (argc < 2) return 2;
  int fd = open(argv[1], O_RDONLY); if (fd < 0) { std::printf("error = cannot open\n"); return 1; }
  struct stat st; fstat(fd, &st);
  void* m = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (m == MAP_FAILED) { std::printf("error = mmap failed\n"); return 1; }
  Rd r{(const uint8_t*)m, (size_t)st.st_size};
  if (r.get<uint32_t>() != 0x46554747u) { std::printf("error = not a GGUF file\n"); return 1; }
  uint32_t ver = r.get<uint32_t>(); uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
  std::printf("gguf.version = %u\ngguf.tensor_count = %llu\nfile.size_bytes = %lld\n", ver, (unsigned long long)nt, (long long)st.st_size);
  for (uint64_t i = 0; i < nkv && r.ok; ++i) { std::string k = clean(r.str()); uint32_t ty = r.get<uint32_t>(); value(r, ty, k, r.ok); }
  std::map<std::string, int> types;
  for (uint64_t i = 0; i < nt && r.ok; ++i) {
    r.str(); uint32_t nd = r.get<uint32_t>(); for (uint32_t d = 0; d < nd && r.ok; ++d) r.get<uint64_t>();
    types[tname(r.get<uint32_t>())]++; r.get<uint64_t>();
  }
  std::printf("tensor.types =");
  for (auto& [k, v] : types) std::printf(" %s:%d", k.c_str(), v);
  std::printf("\nparse.ok = %s\n", r.ok ? "true" : "false");
  munmap(m, (size_t)st.st_size); close(fd);
  return r.ok ? 0 : 1;
}
EOF
xcrun clang++ -std=c++20 -O1 "$T/gguf_info.cpp" -o "$T/gguf_info" 2> "$T/gi.err" || { cat "$T/gi.err"; }

# ---- Ollama and Qwen3 ----------------------------------------------------------
echo "== Ollama"
echo "  $(ollama --version 2>&1 | tail -1)"
if [ -n "$TAG_OVERRIDE" ]; then TAGS="$TAG_OVERRIDE"; else
  TAGS=$(ollama list 2>/dev/null | awk 'NR>1 {print $1}' | grep -i qwen3)
fi
BEST_TAG=""; BEST_GGUF=""; BEST_SIZE=0; SEEN=""
for tag in $TAGS; do
  path=$(ollama show --modelfile "$tag" 2>/dev/null | sed -n 's|^FROM \(/.*\)$|\1|p' | head -1)
  if [ -z "$path" ]; then
    echo "  $tag: no absolute FROM path (Ollama MLX format, not GGUF)"; SEEN="$SEEN $tag(mlx)"; continue
  fi
  magic=$(head -c 4 "$path" 2>/dev/null)
  "$T/gguf_info" "$path" > "$T/info" 2>&1
  # All of this comes from the file, so none of it may reach a program text or
  # shell arithmetic unchecked.
  arch=$(sed -n 's/^general\.architecture = //p' "$T/info" | head -1)
  case "$arch" in *[!A-Za-z0-9_-]*) arch="invalid" ;; esac
  ctx=$(sed -n "s/^${arch}\.context_length = //p" "$T/info" | head -1)
  size=$(sed -n 's/^file\.size_bytes = //p' "$T/info" | head -1)
  case "$size" in *[!0-9]*) size=0 ;; esac
  types=$(sed -n 's/^tensor\.types =//p' "$T/info" | tail -1)
  echo "  $tag: magic=$magic arch=$arch context_length=$ctx size=$(( ${size:-0} / 1000000 )) MB"
  echo "    file:  $path"
  echo "    types: $types"
  for k in block_count attention.head_count attention.head_count_kv attention.key_length embedding_length rope.freq_base attention.layer_norm_rms_epsilon; do
    v=$(sed -n "s/^${arch}\.${k} = //p" "$T/info" | head -1); [ -n "$v" ] && echo "    ${arch}.${k} = $v"
  done
  SEEN="$SEEN $tag($arch)"
  if [ "$magic" = "GGUF" ] && [ "$arch" = "qwen3" ]; then
    if [ -z "$BEST_TAG" ] || [ "${size:-0}" -lt "$BEST_SIZE" ]; then BEST_TAG=$tag; BEST_GGUF=$path; BEST_SIZE=${size:-0}; fi
  fi
done
if [ -n "$BEST_TAG" ]; then
  row "Qwen3 (Ollama)" yes "$BEST_TAG -> GGUF, architecture qwen3" "none"
elif [ -z "$TAGS" ]; then
  row "Qwen3 (Ollama)" no "no qwen3 tag in ollama list" "ask the user; never run ollama pull"
else
  row "Qwen3 (Ollama)" no "found:${SEEN}; none is architecture qwen3" "ask the user; never run ollama pull"
fi

# ---- Metal device limits -------------------------------------------------------
if [ -n "$METAL_CPP_DIR" ]; then
  cat > "$T/probe.cpp" <<'EOF'
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <cstdio>
int main() {
  MTL::Device* d = MTL::CreateSystemDefaultDevice();
  if (!d) { std::printf("  no Metal device\n"); return 1; }
  MTL::Size m = d->maxThreadsPerThreadgroup();
  std::printf("  device %s: recommendedMaxWorkingSetSize %.2f GB, maxBufferLength %.2f GB, threadgroup memory %lu B, max threads %lu, Apple10 %d, Metal4 %d\n",
              d->name()->utf8String(), d->recommendedMaxWorkingSetSize() / 1e9, d->maxBufferLength() / 1e9,
              (unsigned long)d->maxThreadgroupMemoryLength(), (unsigned long)m.width,
              d->supportsFamily(MTL::GPUFamilyApple10), d->supportsFamily(MTL::GPUFamilyMetal4));
  d->release();
  return 0;
}
EOF
  echo "== Metal device"
  xcrun clang++ -std=c++20 -I"$METAL_CPP_DIR" "$T/probe.cpp" -framework Metal -framework Foundation -framework QuartzCore -o "$T/probe" 2>/dev/null && "$T/probe"
fi

# ---- Table ---------------------------------------------------------------------
echo
printf '%-16s|%-7s|%-58s|%s\n' "Item" "Found" "Detail" "Action"
printf '%s\n' "----------------+-------+----------------------------------------------------------+------------------------------"
printf '%s' "$ROWS"
echo
if [ "$ALL_OK" = 1 ]; then
  echo "PREFLIGHT PASS"
  echo "  cmake -B build -DMETAL_CPP_DIR=$METAL_CPP_DIR -DMSL_STD=$MSL && cmake --build build"
  echo "  model: $BEST_TAG"
  echo "  GGUF=$BEST_GGUF"
  exit 0
fi
echo "PREFLIGHT FAIL"
exit 1
