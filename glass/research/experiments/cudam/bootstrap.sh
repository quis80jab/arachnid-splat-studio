#!/bin/bash
# Self-contained local bootstrap; inspect before running. No global installs.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs build generated cache tmp
export TMPDIR="$PWD/tmp"
export PIP_CACHE_DIR="$PWD/cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONDONTWRITEBYTECODE=1
if [ ! -x .venv39/bin/python ]; then
  /usr/bin/python3 -m venv .venv39
fi
.venv39/bin/python -m pip install --only-binary=:all: -r requirements-repro.txt
if [ ! -d source/.git ]; then
  git clone --no-checkout https://github.com/MEHDI342/CUDAM source
  git -C source checkout --detach 8ca0c3b728770ac68f9af8c1462c35d14fb957a0
fi
test "$(git -C source rev-parse HEAD)" = 8ca0c3b728770ac68f9af8c1462c35d14fb957a0
if [ ! -d repaired/.git ]; then
  git clone --shared --no-hardlinks source repaired
  git -C repaired apply ../patches/import-repair.patch ../patches/packaging-only.patch
fi
