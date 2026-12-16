#!/usr/bin/env bash
# Run after the corresponding native toolchain build.
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-linux}
fast=$(cd "${2:-..}" && pwd)
gg="$fast/build-$target/ggml/src"
flags=()
case "$target" in
linux) compiler=g++; strip=strip; output=FieldMeter-Linux; prefix=lib;;
windows) compiler=x86_64-w64-mingw32-g++-posix; strip=x86_64-w64-mingw32-strip; output=FieldMeter.exe; prefix=; flags=(-static -static-libgcc -static-libstdc++ -lshell32);;
*) echo "Choose linux or windows";exit 1;;
esac
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
python3 prepare.py "$fast/native" "$temp"
common=(-std=c++17 -O3 -DNDEBUG -pthread "-ffile-prefix-map=$fast/=fast/" "-ffile-prefix-map=$PWD/=meter/" "-ffile-prefix-map=$temp/=./")
"$compiler" -march=x86-64 "${common[@]}" -c "$fast/native/gate.cpp" -o "$temp/gate.o"
components=("$gg/$prefix"ggml-base.a "$gg/$prefix"ggml-cpu.a "$gg/$prefix"ggml-base.a)
"$compiler" -march=haswell "${common[@]}" -I"$temp" -I"$fast/native" -I"$fast/vendor/ggml/include" meter.cpp "$temp/gate.o" "${components[@]}" "${flags[@]}" -lm -o "$output"
"$strip" "$output"
sha256sum "$output"

