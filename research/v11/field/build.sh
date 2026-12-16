#!/usr/bin/env bash
set -euo pipefail
folder="$(cd "$(dirname "$0")" && pwd)"
gg="$PWD/cpu/vendor/ggml/src"
test -f "$gg/libggml-cpu.so"
c++ -O3 -DNDEBUG -march=haswell -std=c++17 -ffp-contract=off -fPIC -fopenmp -shared -I vendor/ggml/include "$folder/bind.cpp" -L "$gg" -Wl,-rpath,"$gg" -lggml-cpu -lggml-base -o "$folder/mask.so"
c++ -O3 -DNDEBUG -march=haswell -std=c++17 -fno-math-errno -ffp-contract=off -fPIC -fopenmp -shared "$folder/encode.cpp" -o "$folder/encode.so"
