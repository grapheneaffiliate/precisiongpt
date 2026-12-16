#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runtime/proof results
g++ -std=c++17 -O3 -Wall -Wextra -mfpmath=sse -fno-fast-math -ffp-contract=off -frounding-math certify.cpp -o runtime/proof/certify
panel=${1:-runtime/proof/panel.bin}
echo "3a452d1060abb36e989016d0dc285a7617e95559b278685d3a67282b9d1a0fa1  $panel" | sha256sum -c -
args=("$panel")
if [ "$#" -gt 1 ]; then
  echo "c25614df72f1bef6965db764cfea6114b62ec7698330f57a05353e2e855a66fd  $2" | sha256sum -c -
  args+=("$2")
fi
runtime/proof/certify "${args[@]}" >runtime/proof/check.json
mv runtime/proof/check.json results/certificate.json
echo 'Certificate saved in results/certificate.json'

