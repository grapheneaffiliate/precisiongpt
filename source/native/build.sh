#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
target=${1:-linux}
case "$target" in
    windows) opt=(-DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=x86_64 -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc-posix -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++-posix -DCMAKE_RC_COMPILER=x86_64-w64-mingw32-windres -DCMAKE_EXE_LINKER_FLAGS=-static -DGGML_WIN_VER=0x0A00);;
    linux) opt=();;
    *) echo "Use linux or windows"; exit 2;;
esac
cmake -S native -B "build-$target" -G Ninja "${opt[@]}" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX=ON -DGGML_F16C=ON -DGGML_FMA=ON -DGGML_AVX512=OFF -DGGML_CCACHE=OFF -DCMAKE_C_FLAGS="-march=haswell -Wno-unknown-pragmas -ffile-prefix-map=$PWD/=./" -DCMAKE_CXX_FLAGS="-march=haswell -Wno-unknown-pragmas -ffile-prefix-map=$PWD/=./"
cmake --build "build-$target" --target PrecisionGPT --parallel "${JOBS:-4}"
if [ "$target" = windows ]; then
    x86_64-w64-mingw32-strip build-windows/PrecisionGPT.exe
else
    strip build-linux/PrecisionGPT
fi
