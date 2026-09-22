#!/bin/zsh
# Slow poll (every 5 min, up to 2 h): run one ppisp oracle attempt only when the scanstation2 lock is free.
cd /Users/ben/work/lichtfeld-wt-fastmath
O=/Users/ben/work/lichtfeld-ppisp-staging/evidence-v1/oracle
for i in {1..24}; do
  if [ ! -d /Users/ben/work/.scanstation2.lock ]; then
    python3 -B tools/training_parity/cuda_ppisp_oracle.py --run --admission /Users/ben/work/lichtfeld-normal-consistency-cuda-staging/windows_ui_admission.py --grants /Users/ben/work/lichtfeld-ppisp-staging/GRANTS.jsonl --staging $O/slow-$i > $O/slow-$i.stdout 2> $O/slow-$i.stderr
    st=$(python3 -c "import json;print(json.load(open('$O/slow-$i/summary.json'))['status'])" 2>/dev/null)
    echo "slow poll $i status=$st $(date)" >> $O/attempts.log
    case "$st" in blocked_admission_refused|blocked_scanstation2_lock_timeout|"") ;; *) break;; esac
  else
    echo "slow poll $i lock held $(date)" >> $O/attempts.log
  fi
  sleep 300
done
echo ORACLE_DONE >> $O/attempts.log
