#!/usr/bin/env python3
"""Second-stage CPU audit over evidence-v1/runs.json.

1. Cross-run consistency: which sequential warp orders (H_A) satisfy EVERY run
   of the same launch geometry, i.e. is one fixed warp order enough for all
   sampled 12x11 runs? (The 33x32 case has a different warp set and is
   unconstrained by its samples.)
2. Cancellation spread: for each sampled failing depth receiver, the set of
   values reachable by ANY addition order of its own bit-identical terms, the
   relative spread of that set, and whether the frozen depth bound could be met
   by an implementation that does not reproduce the CUDA arrival order.
Nothing here edits bounds or source; it quantifies what the frozen gate asks.
"""
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = Path('/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4/analysis-v2/actual-term-recombinations.json')
REQUEST = Path('/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4/prepared-v4/request.json')


def f32(w):
    return float(np.array([w], dtype=np.uint32).view(np.float32)[0])


def word(x):
    return int(np.array([x], dtype=np.float32).view(np.uint32)[0])


def add(a, b):
    with np.errstate(all='ignore'):
        return word(np.float32(f32(a)) + np.float32(f32(b)))


def fold(seed, terms):
    acc = seed
    for t in terms:
        acc = add(acc, t)
    return acc


def main():
    import sys
    runs_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'evidence-v1/runs.json'
    rows_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROWS
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / 'evidence-v1/cross-run-and-spread.json'
    runs = json.loads(runs_path.read_text())
    rows = json.loads(rows_path.read_text())
    request = json.loads(REQUEST.read_text())
    policy = request['analysis_policy']['primary_policy']['primary']['tolerances']

    # 1. cross-run intersection of sequential warp orders, per warp set
    by_warpset = {}
    for key, run in runs.items():
        ws = tuple(tuple(w) for w in run['warps_present'])
        orders = {tuple(tuple(w) for w in o) for o in run['H_A_sequential_warps']['sequential_warp_orders_matching_all']}
        by_warpset.setdefault(ws, []).append((key, orders))
    intersections = {}
    for ws, items in by_warpset.items():
        common = set.intersection(*[o for _, o in items])
        intersections[str(list(ws))] = dict(runs=[k for k, _ in items], per_run_counts=[len(o) for _, o in items],
                                            common_orders=[[list(w) for w in o] for o in sorted(common)], common_count=len(common))
        # pairwise precedence constraints implied by the common set
        if common:
            warps = list(ws)
            prec = []
            for a, b in itertools.permutations(warps, 2):
                if all(o.index(a) < o.index(b) for o in common):
                    prec.append([list(a), list(b)])
            intersections[str(list(ws))]['precedences_common_to_all_orders'] = prec

    # 2. cancellation spread per sampled receiver (all rows, both fields)
    spread = []
    for r in rows:
        nz = [t for t in r['actual_isolated_term_bits'] if t & 0x7fffffff]
        values = {fold(r['seed_bits'], perm) for perm in itertools.permutations(nz)}
        vals = sorted(f32(v) for v in values)
        cuda = f32(r['actual_cuda_full_bits'])
        apple = f32(r['apple_full_bits'])
        atol, rtol = policy[r['field']]
        bound = atol + rtol * abs(cuda)
        magnitude = max(abs(f32(t)) for t in nz) if nz else 0.0
        spread.append(dict(case=r['case'], field=r['field'], repeat=r['repeat'], receiver=r['receiver'],
                           distinct_reachable_values=len(vals), reachable_min=vals[0], reachable_max=vals[-1],
                           reachable_span=vals[-1] - vals[0], frozen_bound_halfwidth=bound,
                           span_over_bound=(vals[-1] - vals[0]) / bound if bound else None,
                           largest_term_magnitude=magnitude, result_magnitude=abs(cuda),
                           cancellation_ratio=magnitude / abs(cuda) if cuda else None,
                           reachable_values_within_bound=sum(abs(v - cuda) <= bound for v in vals),
                           apple_within_bound=abs(apple - cuda) <= bound,
                           apple_reachable=r['apple_full_bits'] in values, cuda_reachable=r['actual_cuda_full_bits'] in values))
    depth_fail = [s for s in spread if s['field'] == 'depth' and not s['apple_within_bound']]
    summary = dict(
        cross_run=intersections,
        rows=len(spread),
        depth_rows_outside_bound=len(depth_fail),
        depth_rows_outside_bound_with_reachable_span_exceeding_bound=sum(s['span_over_bound'] > 1 for s in depth_fail),
        depth_rows_outside_bound_where_only_a_minority_of_orders_pass=sum(s['reachable_values_within_bound'] < s['distinct_reachable_values'] for s in depth_fail),
        max_cancellation_ratio=max(s['cancellation_ratio'] for s in spread if s['cancellation_ratio']),
        alpha_rows_outside_bound=sum(1 for s in spread if s['field'] == 'alpha' and not s['apple_within_bound']),
        note='reachable set = folds of the bit-identical isolated CUDA terms in every addition order; the frozen bound is the unchanged primary policy')
    out_path.write_text(json.dumps(dict(summary=summary, spread=spread), indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    for s in depth_fail[:8]:
        print(s['case'], s['receiver'], 'reachable', s['distinct_reachable_values'], 'span/bound %.1f' % s['span_over_bound'], 'cancel %.0f' % s['cancellation_ratio'], 'within', s['reachable_values_within_bound'])


if __name__ == '__main__':
    main()
