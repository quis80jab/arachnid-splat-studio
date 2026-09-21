#!/bin/zsh
# Slow poll (every 5 min, up to 2 h): run one controller attempt only when the scanstation2 lock is free.
# The read-only admission preflight refuses while an interactive user (Ben) is logged in and writes no grant.
cd /Users/ben/work/lichtfeld-wt-fastmath
O=/Users/ben/work/lichtfeld-sparsity-staging/evidence-v1/oracle
for i in {1..24}; do
  if [ ! -d /Users/ben/work/.scanstation2.lock ]; then
    python3 -B tools/training_parity/cuda_sparsity_oracle.py --run --admission /Users/ben/work/lichtfeld-normal-consistency-cuda-staging/windows_ui_admission.py --grants /Users/ben/work/lichtfeld-sparsity-staging/GRANTS.jsonl --staging $O/slow-$i > $O/slow-$i.stdout 2> $O/slow-$i.stderr
    status=$(python3 -c "import json;print(json.load(open('$O/slow-$i/summary.json'))['status'])" 2>/dev/null)
    echo "slow poll $i status=$status $(date)" >> $O/attempts.log
    case "$status" in blocked_admission_refused|blocked_scanstation2_lock_timeout|"") ;; *) break;; esac
  else
    echo "slow poll $i lock held by $(cat /Users/ben/work/.scanstation2.lock/owner 2>/dev/null | head -1) $(date)" >> $O/attempts.log
  fi
  sleep 300
done
echo ORACLE_DONE >> $O/attempts.log
