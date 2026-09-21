#!/usr/bin/env python3
"""Per-run H_C satisfiability over ALL receivers, for every within-warp instruction
permutation pi (the PTX order is identity; SASS could differ), plus incremental
union of runs per geometry to locate mutually inconsistent runs."""
import itertools, json, sys, collections
sys.path.insert(0, '/Users/ben/work/lichtfeld-ordered-gather-staging/tools')
from arrival_order_audit import rows_of, fold

NODE_CAP = 300000

def satisfiable(rows, pi):
    """rows: constrained rows. pi: tuple, within-warp issue order of instructions (pi[k] = k-th issued i)."""
    warps = sorted({e[0] for r in rows for e in r.events})
    used = {e for r in rows for e in r.events}
    per_warp = {w: [(w, i) for i in pi if (w, i) in used] for w in warps}
    prefixes = {}
    for r in rows:
        s = set()
        for perm in r.exact:
            for k in range(len(perm) + 1): s.add(perm[:k])
        prefixes[id(r)] = s
    cur = {id(r): () for r in rows}
    placed, placed_set, nodes = [], set(), [0]
    total = sum(len(v) for v in per_warp.values())
    def dfs():
        nodes[0] += 1
        if nodes[0] > NODE_CAP: return None
        if len(placed) == total: return True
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
                res = dfs()
                if res: return res
                placed.pop(); placed_set.discard(nxt)
                if res is None:
                    for r, old in touched: cur[id(r)] = old
                    return None
            for r, old in touched: cur[id(r)] = old
        return False
    res = dfs()
    return res, list(placed) if res else None, nodes[0]

def main():
    dump = json.load(open(sys.argv[1])); out = sys.argv[2]
    groups = {}
    for case in dump:
        for repeat in (1, 2):
            rows = []
            for field in ('depth', 'alpha'):
                for r in rows_of(case, repeat, 1, field):
                    if r.n >= 2 and len(r.exact) < len(set(itertools.permutations(r.events))):
                        rows.append(r)
            groups[(case['name'], repeat)] = (rows, case['width'], case['height'])
    report = {}
    pis = list(itertools.permutations(range(4)))
    per_pi = collections.Counter(); per_pi_geo = collections.defaultdict(collections.Counter)
    for key, (rows, W, H) in sorted(groups.items()):
        if not rows: continue
        geo = '%dx%d' % (W, H)
        entry = {'geometry': geo, 'constrained_rows': len(rows), 'pi': {}}
        for pi in pis:
            res, wit, nodes = satisfiable(rows, pi)
            entry['pi'][str(pi)] = dict(satisfiable=res, nodes=nodes, witness=[list(e) for e in wit] if wit else None)
            if res: per_pi[pi] += 1; per_pi_geo[geo][pi] += 1
        report['%s/repeat-%d' % key] = entry
        ident = entry['pi'][str((0, 1, 2, 3))]
        print('%-44s %6s rows=%5d  identity:%s nodes=%d  pis_ok=%d' % (key[0], key[1], len(rows), ident['satisfiable'], ident['nodes'],
              sum(1 for pi in pis if entry['pi'][str(pi)]['satisfiable'])))
    print('runs satisfiable per pi:', {str(k): v for k, v in per_pi.most_common(8)})
    for geo, c in per_pi_geo.items(): print(geo, {str(k): v for k, v in c.most_common(4)}, 'of', sum(1 for k, (rows, W, H) in groups.items() if rows and '%dx%d' % (W, H) == geo))
    # incremental union for identity pi over 12x11 small_* runs, then ordinary
    for label, pred in (('small_12x11', lambda k, W, H: k[0].startswith(('small_', 'cross_valid')) and W == 12),
                        ('ordinary_12x11', lambda k, W, H: not k[0].startswith(('small_', 'cross_valid')) and W == 12)):
        union = []; ok_runs = []; bad_runs = []
        for key, (rows, W, H) in sorted(groups.items()):
            if not rows or not pred(key, W, H): continue
            res, wit, nodes = satisfiable(union + rows, (0, 1, 2, 3))
            if res: union += rows; ok_runs.append(key)
            else: bad_runs.append((key, res))
        report['union_' + label] = dict(consistent_runs=[list(k) for k in ok_runs], inconsistent_runs=[[list(k), r] for k, r in bad_runs])
        print(label, 'consistent', len(ok_runs), 'inconsistent', len(bad_runs), bad_runs[:10])
        if union:
            res, wit, nodes = satisfiable(union, (0, 1, 2, 3)); print('  witness', wit)
    json.dump(report, open(out, 'w'), indent=1)

if __name__ == '__main__':
    main()
