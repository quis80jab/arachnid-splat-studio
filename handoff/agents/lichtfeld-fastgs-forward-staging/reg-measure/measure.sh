#!/bin/bash
# tank-16 seed 1, 500 it, --rasterizer fastgs --optimizer joint-quantized: control vs each rendered-normal regularizer.
# PriorMap/PriorDepth need prepared prior normals (absent for tank-16); DepthConsistency + Flatten run on the real data.
set -u
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin
BIN=/Users/ben/work/lichtfeld-local-build-fg/training/lichtfeld_mac_train
DS=/Users/ben/work/lichtfeld-local-build/training-evidence/tank-dataset/dataset.json
SEED=/Users/ben/work/splat-glass-mockup/workspace/apple-training/apple-03254992-dfde-406e-8459-3c0d2add8c48/seed.ply
E=/Users/ben/work/lichtfeld-fastgs-forward-staging/reg-measure
run() { # name extra...
  local name=$1; shift
  rm -rf "$E/$name"
  "$BIN" --experimental --dataset "$DS" --seed-ply "$SEED" --output "$E/$name" --iterations 500 --seed 1 \
    --loss l1 --budget-mib 4096 --rasterizer fastgs --optimizer joint-quantized "$@" > "$E/$name.log" 2>&1
  echo "$name rc=$?"
}
run control
run consistency --use-normal-loss 1 --normal-consistency-weight 0.05 --normal-loss-weight 0
run flatten     --use-normal-loss 1 --normal-consistency-weight 0    --normal-loss-weight 0 --normal-flatten-weight 1
run both        --use-normal-loss 1 --normal-consistency-weight 0.05 --normal-loss-weight 0 --normal-flatten-weight 1
