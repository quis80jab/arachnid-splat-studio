#!/usr/bin/env python3
"""Falsify fixed neighbor-order patches with actual isolated CUDA words.

Offline only. This does not prescribe, infer or trace a CUDA scheduler.
"""
import hashlib
import itertools
import json
import struct
from pathlib import Path

H = Path(__file__).resolve().parent
C = H.parent / 'cuda-contributions-v4'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def value(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def fold(seed, words):
    for word in words:
        for v in (seed, word):
            if (v & 0x7f800000) == 0x7f800000 or ((v & 0x7f800000) == 0 and v & 0x7fffffff):
                raise ValueError('Outside finite normal/zero analysis domain')
        seed = struct.unpack('<I', struct.pack('<f', value(seed) + value(word)))[0]
    return seed


def ordered_words(row, width, order):
    receiver = row['receiver']
    potential = [receiver - 1, receiver + 1, receiver - width, receiver + width]
    actual = dict(zip(row['centers'], row['actual_isolated_term_bits']))
    return [actual[potential[j]] for j in order if potential[j] in actual]


def audit():
    output = H / 'evidence-v1'
    output.mkdir(exist_ok=False)
    request = read(C / 'prepared-v4/request.json')
    inputs = {c['name']: c for c in request['inputs']}
    rows = read(C / 'analysis-v2/actual-term-recombinations.json')
    policy = request['analysis_policy']['primary_policy']['primary']['tolerances']
    permutations = list(itertools.permutations(range(4)))
    results, acceptable = [], [set() for _ in rows]
    for order in permutations:
        comparisons = []
        for j, row in enumerate(rows):
            word = fold(row['seed_bits'], ordered_words(row, inputs[row['case']]['width'], order))
            at, rt = policy[row['field']]
            passed = [abs(value(word) - value(w)) <= at + rt * abs(value(w)) for w in row['original_cuda_bits']]
            if all(passed):
                acceptable[j].add(order)
            comparisons.append(dict(case=row['case'], field=row['field'], receiver=row['receiver'], actual_term_repeat=row['repeat'],
                proposed_sum_bits=word, original_cuda_bits=row['original_cuda_bits'], within_original_bounds=passed))
        results.append(dict(order=list(order), failed_receiver_comparisons=sum(not all(c['within_original_bounds']) for c in comparisons),
            failed_reference_comparisons=sum(not v for c in comparisons for v in c['within_original_bounds']), comparisons=comparisons))
    witnesses = []
    for (i, a), (j, b) in itertools.combinations(enumerate(rows), 2):
        if a['repeat'] == b['repeat'] == 1 and a['case'] == b['case'] and a['field'] == b['field'] == 'depth' and not acceptable[i] & acceptable[j]:
            witnesses = [dict(row=rows[k], acceptable_orders=[list(v) for v in sorted(acceptable[k])]) for k in (i, j)]
            break
    if not witnesses:
        raise ValueError('No same-scene disjoint-order witness')
    summary = dict(authority='CPU falsification using actual isolated CUDA output words, not a scheduler observation',
        fixed_direction_orders_tested=len(results), receiver_field_repeat_comparisons_per_order=len(rows),
        original_reference_comparisons_per_order=2 * len(rows),
        minimum_failed_receiver_comparisons=min(r['failed_receiver_comparisons'] for r in results),
        minimum_failed_reference_comparisons=min(r['failed_reference_comparisons'] for r in results),
        qualifying_orders=sum(r['failed_reference_comparisons'] == 0 for r in results),
        direction_legend=['center=receiver-1 (xp write)', 'center=receiver+1 (xm write)', 'center=receiver-width (yp write)', 'center=receiver+width (ym write)'],
        missing_geometric_centers='Skipped when outside linear allocation; inactive in-range centers retain observed zero outputs.',
        first_counterexample=dict(case=witnesses[0]['row']['case'], receivers=[w['row']['receiver'] for w in witnesses], acceptable_order_counts=[len(w['acceptable_orders']) for w in witnesses]),
        unchanged_bounds=policy, source_or_tolerance_edits=False, gpu_or_remote_executed=False,
        scope='Rules out a single global permutation of four neighbor contributions with these seeded sums. Does not rule out all context-dependent scheduling algorithms, prove an actual schedule or justify pixel/case-specific branches.')
    for name, obj in (('orders.json', results), ('counterexample.json', witnesses), ('summary.json', summary)):
        (output / name).write_text(json.dumps(obj, indent=2) + '\n')
    sources = [Path(__file__), C / 'prepared-v4/request.json', C / 'analysis-v2/actual-term-recombinations.json', C / 'result-delivery-manifest.json']
    manifest = dict(inputs={str(p): sha(p) for p in sources}, files={p.name: sha(p) for p in output.iterdir() if p.is_file()})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    audit()
