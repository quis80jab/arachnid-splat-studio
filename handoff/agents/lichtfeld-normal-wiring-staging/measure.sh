#!/bin/bash
# Measurement runs for docs/MAC-NORMAL-TRAINER-WIRING.md (after-change binary).
# Tank 16-frame prepared dataset (no depth): control vs flatten.
# Tank 256-frame prepared metric dataset (depth): control vs anchored SSI vs both.
set -u
E=/Users/ben/work/lichtfeld-normal-wiring-staging/evidence-v1
BIN=/Users/ben/work/lichtfeld-local-build-fm/training/lichtfeld_mac_train
DS16=/Users/ben/work/lichtfeld-local-build/training-evidence/tank-dataset/dataset.json
DS256=/Users/ben/work/splat-glass-mockup/workspace/depth-repair-evidence/tank-prepared-metric/dataset.json
SEED=/Users/ben/work/splat-glass-mockup/workspace/apple-training/apple-03254992-dfde-406e-8459-3c0d2add8c48/seed.ply
cd "$E" || exit 1
shasum -a 256 "$BIN" > after-binary.sha256
shasum -a 256 "$DS256" >> inputs.sha256
run() { # name dataset iterations extra...
  local name=$1 ds=$2 iters=$3; shift 3
  if [ -d "$name" ]; then echo "$name exists, skipping"; return; fi
  "$BIN" --experimental --dataset "$ds" --seed-ply "$SEED" --output "$E/$name" --iterations "$iters" --seed 1 --loss l1 --budget-mib 4096 "$@" > "$name.log" 2>&1
  echo "$name exit $? $(date +%T)"
}
FLAT=(--use-normal-loss 1 --normal-consistency-weight 0)
SSI=(--use-depth-loss 1)
run after20-A "$DS16" 20
run after20-B "$DS16" 20
run after1 "$DS16" 1
BIN_AFTER=$BIN; BIN=$E/lichtfeld_mac_train.before; run before1 "$DS16" 1; BIN=$BIN_AFTER
run after200 "$DS16" 200
run flatten200 "$DS16" 200 "${FLAT[@]}"
run flatten200-w5 "$DS16" 200 "${FLAT[@]}" --normal-flatten-weight 5
run metric-control200 "$DS256" 200
run ssi200 "$DS256" 200 "${SSI[@]}"
run ssi200-depthmode "$DS256" 200 "${SSI[@]}" --depth-loss-mode ssi-depth
run ssi-flatten200 "$DS256" 200 "${SSI[@]}" "${FLAT[@]}"
shasum -a 256 */trained.ply > trained-ply.sha256
