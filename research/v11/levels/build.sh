#!/bin/bash
# From the original research directory after bash build.sh, calibrated/build.sh
# and equaltotal/build.sh have been run.
set -euo pipefail
dest=$(cd "$(dirname "$0")" && pwd)
where="$PWD/cpu/vendor/ggml/src"
test -f "$where/libggml-cpu.so"
g++ -O3 -march=haswell -std=c++17 -fPIC -fopenmp -shared -I vendor/ggml/include "$dest/bind.cpp" -L "$where" -Wl,-rpath,"$where" -lggml-cpu -lggml-base -o "$dest/bind.so"

for k in fit search;do
    g++ -O3 -march=native -std=c++17 -fPIC -fopenmp -shared "$dest/$k.cpp" -o "$dest/$k.so"
done
g++ -O3 -march=native -std=c++17 -fPIC -fopenmp -shared "$dest/meta.cpp" -o "$dest/meta.so"
