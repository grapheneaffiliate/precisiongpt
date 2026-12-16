#!/bin/bash
# Invoke from the original research directory, after its bash build.sh.
set -euo pipefail
dest=$(cd "$(dirname "$0")" && pwd)
libdir="$PWD/cpu/vendor/ggml/src"
test -f "$libdir/libggml-cpu.so"
gccflags=(-O3 -std=c++17 -fopenmp -fPIC -shared)
g++ "${gccflags[@]}" -march=native "$dest/rays.cpp" -o "$dest/rays.so"
g++ "${gccflags[@]}" -march=haswell -I vendor/ggml/include "$dest/pair_bind.cpp" -L "$libdir" -Wl,-rpath,"$libdir" -lggml-cpu -lggml-base -o "$dest/pair_bind.so"

for name in propose solve_pairs; do
    g++ "${gccflags[@]}" -march=native "$dest/$name.cpp" -o "$dest/$name.so"
done
# Reuse the same exact tree evaluator with the translated-square certificate.
# Reports 2 and 4 are replaced by price successes and nonzero-price successes.
sed -e 's/"factor.inc"/"dual.inc"/' -e 's/report\[2\]=removed/report[2]=price_wins/' -e 's/report\[4\]=root_live/report[4]=nonzero_price/' "$dest/solve_pairs.cpp" |
    g++ "${gccflags[@]}" -march=native -I "$dest" -x c++ - -o "$dest/dual.so"
