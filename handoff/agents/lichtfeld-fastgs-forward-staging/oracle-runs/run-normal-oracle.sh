#!/bin/bash
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin
cd /Users/ben/work/lichtfeld-wt-fastgs
ST=/Users/ben/work/lichtfeld-fastgs-forward-staging; SL=/Users/ben/work/.scanstation2.lock
t=0; until mkdir "$SL" 2>/dev/null; do sleep 20; t=$((t+20)); [ $t -ge 2400 ] && { echo "SCANSTATION LOCK TIMEOUT after ${t}s (owner $(cat $SL/owner 2>/dev/null))"; exit 3; }; done
echo $$ > "$SL/owner"; echo "scanstation2 lock taken after ${t}s"
python3 -B tools/training_parity/cuda_fastgs_normal_oracle.py --run --admission $ST/ex2lg2-capture/windows_ui_admission.py --grants $ST/GRANTS.jsonl --staging $ST/oracle-runs > $ST/oracle-runs/normal-run-1.log 2>&1; rc=$?
rm -f "$SL/owner"; rmdir "$SL"; echo "oracle rc=$rc; scanstation2 lock released"
