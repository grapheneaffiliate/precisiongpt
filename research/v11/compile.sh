#!/bin/bash
# From the staged engine directory. Its shared CPU libraries must already exist.
set -euo pipefail
test -f cpu/libpacked.so
test -f cpu/liboperand.so
g++ -O3 -std=c++17 -march=native -fopenmp -fPIC -shared ../calibrated/rounding.cpp -o ../calibrated/descent.so
bash ../equaltotal/build.sh
bash ../levels/build.sh

