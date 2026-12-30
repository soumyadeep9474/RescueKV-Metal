#!/bin/zsh
# The evaluation texts, made from files that come with macOS and Xcode.
# Nothing is downloaded, and the texts are not part of this repository:
# results name them by SHA-256.
#
#   scripts/texts.sh [DIR]      (default: build/texts)
#
#   manual.txt   the zsh manual, 80 columns wide; the text of the first results
#   prose.txt    the Vim user manual: a book in English
#   code.txt     Python source: four modules of the standard library
#   russian.txt  the macOS license and the Vim tutor in Russian
#   switch.txt   pieces of about 3,000 bytes in turn from prose, code, Russian,
#                German and Chinese
#
# Another version of macOS or Xcode gives other texts. The script says so when
# a text is not the one the results were measured on.
set -euo pipefail
cd "${0:A:h}/.."
OUT=${1:-build/texts}
mkdir -p "$OUT"
export LC_ALL=C

VIM=(/usr/share/vim/vim*/doc(N[-1]:h))
LICENSE="/System/Library/CoreServices/Setup Assistant.app/Contents/Resources"
PYTHON=$(xcode-select -p)/Library/Frameworks/Python3.framework/Versions/Current/lib
MODULES=($PYTHON/python3*(N[1]))
[ -n "$VIM" ] && [ -d "$LICENSE" ] && [ -n "$MODULES" ] || { echo "cannot find Vim, the macOS license or Xcode's Python" >&2; exit 1; }

# language NAME LPROJ TUTOR: the license and the Vim tutor in one language.
language() {
  /usr/bin/textutil -convert txt -encoding UTF-8 -stdout "$LICENSE/$2.lproj/OSXSoftwareLicense.rtf"
  cat $VIM/tutor/tutor1.$3 $VIM/tutor/tutor2.$3(N)
}

MANWIDTH=80 LC_ALL=en_US.UTF-8 man zshall 2>/dev/null | LC_ALL=en_US.UTF-8 col -b > "$OUT/manual.txt"
cat $VIM/doc/usr_*.txt > "$OUT/prose.txt"
cat $MODULES/{argparse,inspect,typing,subprocess}.py > "$OUT/code.txt"
language ru ru ru > "$OUT/russian.txt"

parts=$(mktemp -d)
trap 'rm -rf "$parts"' EXIT
language de de de > "$parts/de.txt"
language zh zh_CN zh_cn > "$parts/zh.txt"
# Whole lines from each file in turn, until the first file is used up.
awk -v piece=3000 '
  function next_piece(f,    n, line) {
    n = 0
    while (n < piece) {
      if ((getline line < f) <= 0) return 0
      print line
      n += length(line) + 1
    }
    return 1
  }
  BEGIN { for (;;) for (i = 1; i < ARGC; ++i) if (!next_piece(ARGV[i])) exit }
' "$OUT/prose.txt" "$OUT/code.txt" "$OUT/russian.txt" "$parts/de.txt" "$parts/zh.txt" > "$OUT/switch.txt"

while read -r sha name; do
  got=$(shasum -a 256 "$OUT/$name" | cut -d' ' -f1)
  if [ "$got" = "$sha" ]; then print "$name  $got"
  else print "$name  $got  (the results were measured on $sha)"; fi
done <<'END'
e7f50da3156d389bc07febd72a80aa6c488473c7b41a4f0a66a71cf434addd7d manual.txt
c54bc92691c997bbcee781fa9be45fb5107d0f69000f506705bf02f893699d7c prose.txt
5ff7ef847f694f2fd24c56fed8063b4e73022319b1d6e623a6f82f3cd0777a6b code.txt
135da18e7dc3f57b3bd87ced59302f076e6ba34f5f1b5a1acb4bcb76fcb2d2dd russian.txt
7eabcd6c31ac48af9d021bfa0d333ac5fc8eb1c6b134140ca71ec1c9845d9eca switch.txt
END
