#!/usr/bin/env bash
set -euo pipefail
python fetch.py
cmake -S . -B cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_CUDA=OFF -DGGML_OPENMP=ON -DGGML_LLAMAFILE=OFF -DBUILD_SHARED_LIBS=ON
cmake --build cpu --parallel 4
