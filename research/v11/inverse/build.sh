#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fPIC -shared -fno-fast-math -Wall -Wextra -Werror proposal.cpp -o proposal.so
