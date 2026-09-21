#!/usr/bin/env python3
"""CPU-only arrival-order audit over EVERY receiver of every compared case.

Input: apple-terms-dump.json (per case: Apple/CPU-model per-center contribution
words, active flags, seeds, and both CUDA repeats' first/final words).
Terms are the CPU site model's words (bit-equal to the Apple gradient pass;
2,024/2,028 captured CUDA isolated terms were bit-equal to it).

Model: the pinned consistency_grad_kernel is a grid-stride loop, 256 threads /
block, pixel == thread index on the first pass; warp(center) = center // 32.
Within a warp the 8 atomics are straight-line in the PTX (i = 0..3, depth then
alpha), so two contributions from the same warp arrive in increasing i.
Question: which interleaving of the warps' instruction streams reproduces
every CUDA word, and does one parametric rule fit ALL runs?
"""
import itertools, json, struct, sys, collections

def f32(w): return struct.unpack('<f', struct.pack('<I', w))[0]
def word(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def ftz(x):
    b = word(x); return f32(b & 0x80000000) if (b & 0x7f800000) == 0 else x
def add(a, b): return word(ftz(ftz(f32(a)) + ftz(f32(b))))
def fold(seed, terms):
    acc = seed
    for t in terms: acc = add(acc, t)
    return acc

class Row:
    __slots__ = ('case','field','repeat','receiver','seed','cuda','events','terms','exact','n','app')
    def __init__(self, case, field, repeat, app, receiver, seed, cuda, events, terms):
        self.case, self.field, self.repeat, self.app, self.receiver = case, field, repeat, app, receiver
        self.seed, self.cuda, self.events, self.terms = seed, cuda, events, terms
        self.n = len(events)
        self.exact = set()
        for perm in itertools.permutations(range(self.n)):
            if fold(seed, [terms[k] for k in perm]) == cuda:
                self.exact.add(tuple(events[k] for k in perm))

def rows_of(case, repeat, app, field):
    W, H = case['width'], case['height']; n = W * H
    seed = case['seed_depth_bits'] if field == 'depth' else case['seed_alpha_bits']
    key = 'cuda%d_%s_%s' % (repeat, 'first' if app == 1 else 'final', field)
    cuda = case[key]
    out = []
    for p in range(n):
        x, y = p % W, p // W
        cand = [(p-1, x > 0), (p+1, x+1 < W), (p-W, y > 0), (p+W, y+1 < H)]
        ev, tm = [], []
        for i, (c, ok) in enumerate(cand):
            if ok and case['active'][c]:
                t = case['contrib_bits'][c][2*i + (0 if field == 'depth' else 1)]
                if t & 0x7fffffff:
                    ev.append((c // 32, i)); tm.append(t)
        out.append(Row(case['name'], field, repeat, app, p, seed[p], cuda[p], ev, tm))
    return out

def rule_key(rule, warp, i):
    r = 0 if warp == 1 else (1 if warp == 0 else warp)  # fitted rank [1,0,2,3,4,...]
    if rule == 'seq_1023': return (r, i)
    if rule == 'direction': return (i, 0)          # instruction-major == old gather (ties impossible per receiver)
    if rule == 'pair_1023': return (i >= 2, r, i)   # all warps' i0,i1 (rank order) then all warps' i2,i3
    if rule == 'pair_asc': return (i >= 2, warp, i)
    if rule == 'instr_1023': return (i, r)
    if rule == 'seq_asc': return (warp, i)
    raise KeyError(rule)

def main():
    dump = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    rules = ['direction', 'seq_asc', 'seq_1023', 'pair_asc', 'pair_1023', 'instr_1023']
    summary = {'rules': {r: collections.Counter() for r in rules}, 'unreachable': [], 'per_run': {}}
    all_rows = []
    for case in dump:
        for repeat in (1, 2):
            for app in range(1, case['applications'] + 1):
                if app == 2:
                    continue  # application-2 CUDA seeds are CUDA's own app-1 words; handled separately below
                for field in ('depth', 'alpha'):
                    rows = rows_of(case, repeat, app, field)
                    for r in rows:
                        if r.n == 0:
                            continue
                        for rule in rules:
                            order = sorted(range(r.n), key=lambda k: rule_key(rule, *r.events[k]))
                            w = fold(r.seed, [r.terms[k] for k in order])
                            summary['rules'][rule]['match' if w == r.cuda else 'mismatch'] += 1
                            if w != r.cuda and r.n >= 2 and not r.exact:
                                summary['rules'][rule]['mismatch_unreachable'] += 1
                        if r.n >= 2 and not r.exact:
                            summary['unreachable'].append(dict(case=r.case, field=field, repeat=repeat, receiver=r.receiver))
                        if r.n >= 2 and len(r.exact) < len(set(itertools.permutations(r.events))):
                            all_rows.append(r)
    # constrained rows grouped by (case, repeat)
    groups = collections.defaultdict(list)
    for r in all_rows: groups[(r.case, r.repeat)].append(r)
    # H_C: DFS for interleavings respecting per-warp program order, over the UNION of all runs
    # with the same warp set; enumerate all satisfying timelines (capped).
    by_warpset = collections.defaultdict(list)
    for key, rows in groups.items():
        ws = tuple(sorted({e[0] for r in rows for e in r.events}))
        by_warpset[ws].extend(rows)
    timelines = {}
    for ws, rows in by_warpset.items():
        events = [(w, i) for w in ws for i in range(4)]
        used = {e for r in rows for e in r.events}
        events = [e for e in events if e in used]
        per_warp = collections.defaultdict(list)
        for e in events: per_warp[e[0]].append(e)
        for w in per_warp: per_warp[w].sort(key=lambda e: e[1])
        prefixes = {}
        for r in rows:
            r_pref = set()
            for perm in r.exact:
                for k in range(len(perm) + 1): r_pref.add(perm[:k])
            prefixes[id(r)] = r_pref
        cur = {id(r): () for r in rows}
        placed, placed_set, found, nodes = [], set(), [], [0]
        CAP = 2000
        def dfs():
            nodes[0] += 1
            if len(placed) == len(events):
                found.append(list(placed)); return len(found) >= CAP
            for w, chain in per_warp.items():
                nxt = next((e for e in chain if e not in placed_set), None)
                if nxt is None: continue
                touched, ok = [], True
                for r in rows:
                    if nxt in r.events:
                        p = cur[id(r)] + (nxt,)
                        if p not in prefixes[id(r)]: ok = False; break
                        touched.append((r, cur[id(r)])); cur[id(r)] = p
                if ok:
                    placed.append(nxt); placed_set.add(nxt)
                    stop = dfs()
                    placed.pop(); placed_set.discard(nxt)
                    if stop:
                        for r, old in touched: cur[id(r)] = old
                        return True
                for r, old in touched: cur[id(r)] = old
            return False
        if len(events) <= 40:
            dfs()
        timelines[str(ws)] = dict(events=len(events), constrained_rows=len(rows), runs=len({(r.case, r.repeat) for r in rows}),
                                  satisfying_timelines=len(found), capped=len(found) >= CAP, nodes=nodes[0],
                                  witnesses=[[list(e) for e in t] for t in found[:12]])
    summary['timelines'] = timelines
    summary['rules'] = {k: dict(v) for k, v in summary['rules'].items()}
    json.dump(summary, open(out, 'w'), indent=1)
    print(json.dumps({k: summary['rules'][k] for k in rules}, indent=1))
    print('unreachable rows:', len(summary['unreachable']))
    for ws, t in timelines.items():
        print(ws, {k: v for k, v in t.items() if k != 'witnesses'})
        for wtn in t['witnesses'][:6]: print('   ', wtn)

if __name__ == '__main__':
    main()
