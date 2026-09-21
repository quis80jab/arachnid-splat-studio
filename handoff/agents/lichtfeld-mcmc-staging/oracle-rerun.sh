#!/bin/zsh
# Re-arm the mcmc oracle (it polls the scanstation2 lock 40 min per run) until it produces a verdict other than a lock timeout.
cd /Users/ben/work/lichtfeld-wt-fastmath
O=/Users/ben/work/lichtfeld-mcmc-staging/evidence-v1/oracle-rerun
for attempt in 1 2 3 4 5 6; do
  python3 -B tools/training_parity/cuda_mcmc_oracle.py --run --admission /Users/ben/work/lichtfeld-normal-consistency-cuda-staging/windows_ui_admission.py --grants /Users/ben/work/lichtfeld-mcmc-staging/GRANTS.jsonl --staging $O/attempt-$attempt > $O/attempt-$attempt.stdout 2> $O/attempt-$attempt.stderr
  rc=$?
  status=$(python3 -c "import json,sys;print(json.load(open('$O/attempt-$attempt/summary.json'))['status'])" 2>/dev/null)
  echo "attempt $attempt rc=$rc status=$status $(date)" >> $O/attempts.log
  [ "$status" = "blocked_scanstation2_lock_timeout" ] || break
done
echo ORACLE_RERUN_DONE >> $O/attempts.log
