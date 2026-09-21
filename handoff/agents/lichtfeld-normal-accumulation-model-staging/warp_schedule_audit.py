#!/usr/bin/env python3
"""Source-supported CUDA accumulation-schedule audit. CPU only; no GPU, no remote.

Question: can the pinned `consistency_grad_kernel` launch geometry explain the
actual CUDA depth/alpha gradient words that no fixed neighbor-direction order
could (accumulation-order-v5)?

Source facts used (pinned 02f40876803a2cfb78c9602be2dc05a4e433280f,
src/training/kernels/normal_consistency_loss.cu):
  * kThreadsPerBlock = 256, kMaxBlocks = 1024, one pixel per thread on the
    first grid-stride pass (every audited case has pixels <= 256*1024).
  * accumulate_depth_normal_backward scatters from center idx to
    neighbor_idx[i] = {idx+1, idx-1, idx+width, idx-width} for i = 0..3 with
    two atomicAdd per i (depth, then alpha), in PROGRAM ORDER.
  * A receiver r therefore gets: i=0 from center r-1, i=1 from r+1,
    i=2 from r-width, i=3 from r+width. These are exactly the direction
    indices 0..3 of accumulation-order-v5 (xp, xm, yp, ym writes).

Model (a hypothesis about hardware ordering, NOT a proof of a scheduler):
  * Threads of one warp issue instruction i for all lanes before i+1, so two
    contributions to the same receiver from the same warp arrive in
    increasing i.
  * Different warps (and blocks) interleave in an unknown but, for these
    captures, reproducible way.
  * Consequently the CUDA word must equal a fold of the terms in SOME linear
    extension of the per-warp program order. Three nested hypotheses:
      H_A  warps run to completion one after another (a warp permutation);
      H_B  instruction-major (all warps' i before i+1): identical to the
           fixed direction order [0,1,2,3] that already fails;
      H_C  any interleaving respecting per-warp program order (DFS search
           for one timeline satisfying every sampled receiver of a run).

All folding uses IEEE-754 binary32 round-to-nearest-even addition via numpy
(single rounding), matching atomicAdd on float. Zero terms are dropped
because x + (+/-0) == x for finite nonzero x (the seeds are nonzero).
"""
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGING = Path('/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4')
ROWS = STAGING / 'analysis-v2/actual-term-recombinations.json'
REQUEST = STAGING / 'prepared-v4/request.json'
PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f'
THREADS = 256
WARP = 32
MAX_BLOCKS = 1024
DFS_NODE_BUDGET = 5_000_000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def f32(word):
    return np.array([word], dtype=np.uint32).view(np.float32)[0]


def word(x):
    return int(np.array([x], dtype=np.float32).view(np.uint32)[0])


def add(a_word, b_word):
    with np.errstate(all='ignore'):
        return word(np.float32(f32(a_word)) + np.float32(f32(b_word)))


def fold(seed, terms):
    acc = seed
    for t in terms:
        acc = add(acc, t)
    return acc


def is_zero(w):
    return (w & 0x7fffffff) == 0


def event_of(center, instruction):
    block = center // THREADS
    thread = center % THREADS
    return (block, thread // WARP, instruction)


def within(a_word, b_word, atol, rtol):
    a, b = float(f32(a_word)), float(f32(b_word))
    return np.isfinite(a) and np.isfinite(b) and abs(a - b) <= atol + rtol * abs(b)


class Row:
    def __init__(self, raw, width, height):
        self.raw = raw
        self.width, self.height = width, height
        self.case = raw['case']
        self.field = raw['field']
        self.repeat = raw['repeat']
        self.receiver = raw['receiver']
        self.seed = raw['seed_bits']
        self.cuda = raw['actual_cuda_full_bits']
        self.original = list(raw['original_cuda_bits'])
        self.apple = raw['apple_full_bits']
        r = self.receiver
        potential = [r - 1, r + 1, r - width, r + width]  # instruction i -> center
        actual = dict(zip(raw['centers'], raw['actual_isolated_term_bits']))
        self.terms = {}  # event -> term word (nonzero only)
        for i, c in enumerate(potential):
            if c in actual and not is_zero(actual[c]):
                if c // THREADS >= MAX_BLOCKS:
                    raise ValueError('grid-stride second pass not modelled')
                self.terms[event_of(c, i)] = actual[c]
        self.events = list(self.terms)
        # acceptable permutations of this row's own events (exact CUDA word)
        self.exact = set()
        self.bounded = set()
        for perm in itertools.permutations(self.events):
            w = fold(self.seed, [self.terms[e] for e in perm])
            if w == self.cuda:
                self.exact.add(perm)
        self.exact_prefixes = {perm[:k] for perm in self.exact for k in range(len(perm) + 1)}

    def value_for(self, timeline):
        order = [e for e in timeline if e in self.terms]
        return fold(self.seed, [self.terms[e] for e in order])


def hypothesis_A(rows, warps):
    """Warps run sequentially in some permutation; program order inside."""
    matches = []
    best = None
    for perm in itertools.permutations(warps):
        timeline = [(b, w, i) for (b, w) in perm for i in range(4)]
        failed = [r.receiver for r in rows if r.value_for(timeline) != r.cuda]
        if not failed:
            matches.append([list(p) for p in perm])
        if best is None or len(failed) < best[0]:
            best = (len(failed), [list(p) for p in perm], failed)
    return dict(sequential_warp_orders_matching_all=matches,
                best_failed_receivers=best[0], best_order=best[1], best_failed=best[2])


def hypothesis_C(rows, warps):
    """General linear extension of per-warp program order; DFS with pruning."""
    events = [(b, w, i) for (b, w) in warps for i in range(4)]
    used_events = {e for r in rows for e in r.events}
    events = [e for e in events if e in used_events]  # unconstrained events are irrelevant
    per_warp = defaultdict(list)
    for e in events:
        per_warp[(e[0], e[1])].append(e)
    for k in per_warp:
        per_warp[k].sort(key=lambda e: e[2])
    nodes = 0
    placed = []
    placed_set = set()
    prefixes = {id(r): () for r in rows}
    result = {'satisfiable': None, 'witness': None, 'nodes': 0, 'budget_exhausted': False}

    def consistent(row, prefix):
        return prefix in row.exact_prefixes

    def dfs():
        nonlocal nodes
        nodes += 1
        if nodes > DFS_NODE_BUDGET:
            result['budget_exhausted'] = True
            return False
        if len(placed) == len(events):
            return True
        for key, chain in per_warp.items():
            # next unplaced event of this warp
            nxt = next((e for e in chain if e not in placed_set), None)
            if nxt is None:
                continue
            # tentatively place
            touched = []
            ok = True
            for r in rows:
                if nxt in r.terms:
                    p = prefixes[id(r)] + (nxt,)
                    if not consistent(r, p):
                        ok = False
                        break
                    touched.append((r, prefixes[id(r)]))
                    prefixes[id(r)] = p
            if ok:
                placed.append(nxt)
                placed_set.add(nxt)
                if dfs():
                    return True
                placed.pop()
                placed_set.discard(nxt)
            for r, old in touched:
                prefixes[id(r)] = old
            if result['budget_exhausted']:
                return False
        return False

    sat = dfs()
    result['satisfiable'] = sat if not result['budget_exhausted'] else None
    result['witness'] = [list(e) for e in placed] if sat else None
    result['nodes'] = nodes
    result['events_constrained'] = len(events)
    return result


def main():
    rows_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROWS
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'evidence-v1'
    rows_raw = json.loads(rows_path.read_text())
    request = json.loads(REQUEST.read_text())
    inputs = {c['name']: c for c in request['inputs']}
    policy = request['analysis_policy']['primary_policy']['primary']['tolerances']
    rows = []
    for raw in rows_raw:
        width = raw.get('width') or inputs[raw['case']]['width']
        height = raw.get('height') or inputs[raw['case']]['height']
        rows.append(Row(raw, width, height))

    # Self-checks against the frozen analysis: direction order reproduces Apple,
    # every CUDA word is reachable by some permutation of its own terms.
    apple_ok = sum(fold(r.seed, [r.terms[e] for e in sorted(r.events, key=lambda e: e[2])]) == r.apple for r in rows)
    reachable = sum(bool(r.exact) for r in rows)
    fixed_direction_all = all(fold(r.seed, [r.terms[e] for e in sorted(r.events, key=lambda e: e[2])]) == r.cuda for r in rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r.case, r.repeat)].append(r)

    report = {}
    a_all = c_all = 0
    for key in sorted(groups):
        grp = groups[key]
        warps = sorted({(e[0], e[1]) for r in grp for e in r.events})
        hA = hypothesis_A(grp, warps)
        hC = hypothesis_C(grp, warps)
        # per-field view of H_A so a depth-only or alpha-only fit is visible
        per_field = {}
        for field in ('depth', 'alpha'):
            sub = [r for r in grp if r.field == field]
            per_field[field] = hypothesis_A(sub, warps)['sequential_warp_orders_matching_all']
        a_all += bool(hA['sequential_warp_orders_matching_all'])
        c_all += bool(hC['satisfiable'])
        report['%s/repeat-%d' % key] = dict(
            case=key[0], repeat=key[1], receivers=[r.receiver for r in grp], fields=[r.field for r in grp],
            width=grp[0].width, height=grp[0].height,
            pixels=grp[0].width * grp[0].height,
            blocks=min((grp[0].width * grp[0].height + THREADS - 1) // THREADS, MAX_BLOCKS),
            warps_present=[list(w) for w in warps],
            per_row=[dict(receiver=r.receiver, field=r.field, events=[list(e) for e in r.events],
                          exact_permutations=[[list(e) for e in p] for p in sorted(r.exact)],
                          bounded_by_policy=within(r.apple, r.cuda, *policy[r.field]))
                     for r in grp],
            H_A_sequential_warps=hA, H_A_per_field=per_field, H_C_general_interleaving=hC)

    summary = dict(
        authority='CPU-only offline audit of actual isolated CUDA output words against the pinned kernel launch geometry; hypotheses about atomic arrival order, not a scheduler observation',
        pinned_ref=PIN, kernel='src/training/kernels/normal_consistency_loss.cu consistency_grad_kernel',
        launch_geometry=dict(threads_per_block=THREADS, max_blocks=MAX_BLOCKS, warp=WARP, scatter_program_order=['idx+1', 'idx-1', 'idx+width', 'idx-width']),
        rows=len(rows), runs=len(groups),
        self_check_direction_order_equals_apple_rows=apple_ok,
        self_check_cuda_word_reachable_by_own_terms_rows=reachable,
        H_B_instruction_major_equals_fixed_direction_order=True,
        H_B_matches_all_rows=fixed_direction_all,
        runs_with_a_sequential_warp_order_matching_all_rows=a_all,
        runs_with_a_general_interleaving_matching_all_rows=c_all,
        dfs_node_budget=DFS_NODE_BUDGET,
        gpu_or_remote_executed=False, source_or_tolerance_edits=False,
        unchanged_bounds=policy,
        scope='If H_C is unsatisfiable for any run, per-warp program order plus some warp interleaving cannot explain that run and the model is falsified. If satisfiable everywhere, the model is consistent with the samples but not proven; a fitted timeline is not a production ordering.')
    out = out_dir
    out.mkdir(exist_ok=False)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'runs.json').write_text(json.dumps(report, indent=2) + '\n')
    manifest = dict(inputs={str(p): sha(p) for p in (Path(__file__), rows_path, REQUEST)},
                    files={p.name: sha(p) for p in out.iterdir() if p.is_file()})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    for k, v in report.items():
        print(k, 'H_A orders:', len(v['H_A_sequential_warps']['sequential_warp_orders_matching_all']),
              'best_failed:', v['H_A_sequential_warps']['best_failed_receivers'],
              'H_C:', v['H_C_general_interleaving']['satisfiable'], 'nodes', v['H_C_general_interleaving']['nodes'])


if __name__ == '__main__':
    main()
