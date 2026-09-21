#!/bin/bash
# tank-16 seed 1: pinhole vs fastgs x dense-fp32 / joint-quantized x 200 / 1000 iterations. One GPU-lock span per run.
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin
B=/Users/ben/work/lichtfeld-local-build-fg/training; ST=/Users/ben/work/lichtfeld-fastgs-forward-staging/tank16
DS=/Users/ben/work/lichtfeld-local-build/training-evidence/tank-dataset/dataset.json; SEED=$ST/seed.ply
L=/Users/ben/work/.lichtfeld-mac-gpu.lock
for it in 200 1000; do for ras in vulkan-pinhole fastgs; do for opt in dense-fp32 joint-quantized; do
  name="${ras}-${opt}-${it}"; out=$ST/run-$name; [ -d "$out" ] && { echo "skip $name"; continue; }
  t=0; until mkdir "$L" 2>/dev/null; do sleep 20; t=$((t+20)); [ $t -ge 2400 ] && { echo "LOCK TIMEOUT for $name"; exit 3; }; done; echo $$ > "$L/owner"
  start=$(date +%s)
  $B/lichtfeld_mac_train --experimental --dataset $DS --seed-ply $SEED --output $out --iterations $it --seed 1 --rasterizer $ras --optimizer $opt > $ST/$name.log 2>&1; rc=$?
  end=$(date +%s); rm -f "$L/owner"; rmdir "$L"
  echo "$name rc=$rc wall=$((end-start))s" >> $ST/measure-progress.txt
done; done; done
echo DONE >> $ST/measure-progress.txt
