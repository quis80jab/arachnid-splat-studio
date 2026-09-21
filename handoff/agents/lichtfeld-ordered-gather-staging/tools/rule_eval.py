#!/usr/bin/env python3
"""Fold every receiver of every run under candidate arrival-order rules and compare
to both CUDA repeats' words; apply the frozen bounds to each mismatch."""
import json, sys, collections, struct
sys.path.insert(0, '/Users/ben/work/lichtfeld-ordered-gather-staging/tools')
from arrival_order_audit import rows_of, fold, f32

TOL = {'depth': (5e-7, 1e-4), 'alpha': (1e-6, 1e-4)}
SLOT = {0: (3, 4), 1: (0, 2), 2: (1, 5), 3: (6, 7)}  # fitted 12x11: 1A 2A 1B 0A 0B 2B 3A 3B

def key(rule, warp, i):
    rank = 0 if warp == 1 else (1 if warp == 0 else warp)
    ph = 1 if i >= 2 else 0
    if rule == 'direction': return (i,)
    if rule == 'seq_1023': return (rank, i)
    if rule == 'phase_fit':
        slot = SLOT[warp][ph] if warp < 4 else 8 + 2 * (warp - 4) + ph
        return (slot, i)
    if rule == 'phase_fit_alt':  # 0A 0B before 2A? no: alternative placing warp 0 after 2B (unconstrained region)
        alt = {0: (5, 6), 1: (0, 2), 2: (1, 3), 3: (7, 8)}
        slot = alt[warp][ph] if warp < 4 else 9 + 2 * (warp - 4) + ph
        return (slot, i)
    raise KeyError

def within(a, b, field):
    atol, rtol = TOL[field]; a, b = f32(a), f32(b)
    return abs(a - b) <= atol + rtol * abs(b)

def main():
    dump = json.load(open(sys.argv[1]))
    rules = ['direction', 'seq_1023', 'phase_fit', 'phase_fit_alt']
    stats = {r: collections.defaultdict(collections.Counter) for r in rules}
    detail = {r: [] for r in rules}
    for case in dump:
        geo = '%dx%d' % (case['width'], case['height'])
        kind = 'tiny' if case['name'].startswith(('small_', 'cross_valid')) else 'other'
        for repeat in (1, 2):
            for field in ('depth', 'alpha'):
                for r in rows_of(case, repeat, 1, field):
                    if r.n == 0: continue
                    for rule in rules:
                        order = sorted(range(r.n), key=lambda k: key(rule, *r.events[k]))
                        w = fold(r.seed, [r.terms[k] for k in order])
                        s = stats[rule][(kind, geo)]
                        s['rows'] += 1
                        if w != r.cuda:
                            s['raw_mismatch'] += 1
                            if not within(w, r.cuda, field):
                                s['outside_bound'] += 1
                                detail[rule].append((case['name'], repeat, field, r.receiver, hex(w), hex(r.cuda), r.n, len(r.exact)))
    for rule in rules:
        print('==', rule)
        tot = collections.Counter()
        for k in sorted(stats[rule]):
            print('  ', k, dict(stats[rule][k])); tot.update(stats[rule][k])
        print('   TOTAL', dict(tot))
    print('== phase_fit outside-bound detail')
    for d in detail['phase_fit']: print('  ', d)
    json.dump({r: {str(k): dict(v) for k, v in stats[r].items()} for r in rules} | {'phase_fit_outside_bound': detail['phase_fit']},
              open(sys.argv[2], 'w'), indent=1)

main()
