#!/usr/bin/env python3
"""Offline analysis of the completed, immutable full-Foundation Apple attempt.

Recompute the original CUDA predicate from raw words. Keep mathematical tests
independent. No shader/source edits and no process/device execution.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAPTURE = Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
BASELINE = Path('/Users/ben/work/lichtfeld-local-build/training-evidence/normal-consistency-cuda-apple-initial-20260921.json')
FIELD_KEYS = dict(normal='normalBits', depth='depthBits', alpha='alphaBits', loss='lossBits', diagnostic='diagnosticsBits')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def val(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def actual(case, field, application):
    if field == 'diagnostic':
        return case['finals_bits'][:5]
    if field == 'loss':
        return case['loss_bits']
    return case[('first_grad_' if application == 1 else 'grad_') + field + '_bits']


def failure_keys(report):
    return {(c['name'], d['field'], d['application'], d['repeat'], d['index'])
            for c in report['cases'] for d in c.get('differences', []) if not d['withinPolicy']}


def analyze(out):
    out = Path(out).resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise ValueError('New local evidence child required')
    out.mkdir(exist_ok=False)
    attempt = HERE / 'prepared/attempt'
    request = read(HERE / 'prepared/request.json')
    release = read(attempt / 'gpu-slot-release.json')
    if not release['completed'] or not release['gpu_slot_released'] or release['live_owned_child_processes'] or len(release['runs']) != 2:
        raise ValueError('Attempt did not complete/reap as declared')
    if release['request_sha256'] != sha(HERE / 'prepared/request.json'):
        raise ValueError('Request identity mismatch')
    manifests = read(CAPTURE / 'manifest.json')['files']
    for name, digest in manifests.items():
        if sha(CAPTURE / name) != digest:
            raise ValueError('Actual CUDA evidence drift: ' + name)
    reports = []
    for repeat, entry in enumerate(release['runs'], 1):
        file = attempt / f'apple-full-repeat-{repeat}.json'
        if sha(file) != entry['report_sha256'] or file.stat().st_size != entry['report_bytes']:
            raise ValueError('Apple report identity mismatch')
        report = read(file)
        if report['tolerances'] != request['policy']['primary']['tolerances']:
            raise ValueError('Numeric policy changed')
        reports.append(report)
    cuda = [{c['name']: c for c in read(CAPTURE / f'run-{i}.json')} for i in (1, 2)]
    model = read(ROOT / 'audit-20260921-v3/candidate-audit.json')['models']['candidate_tangent_fma_rn']
    modeled = {c['name']: c for c in model['cases']}
    bounds = dict(request['policy']['primary']['tolerances'])
    bounds['diagnostic'] = bounds.pop('diagnostics')
    statistics, failures = [], []
    for apple_repeat, report in enumerate(reports, 1):
        counts = collections.Counter()
        records = []
        for case in report['cases']:
            if case.get('refused') or 'outputs' not in case:
                continue
            prediction = {(d['field'], d['application'], d['repeat'], d['index']): d for d in modeled[case['name']]['differences']}
            declared_diffs = {(d['field'], d['application'], d['repeat'], d['index']): d for d in case['differences']}
            for output in case['outputs']:
                application = output['application']
                for cuda_repeat, cases in enumerate(cuda, 1):
                    source = cases[case['name']]
                    for field, output_key in FIELD_KEYS.items():
                        expected = actual(source, field, application)
                        if len(output[output_key]) != len(expected):
                            raise ValueError('Extent mismatch')
                        for i, (apple, reference) in enumerate(zip(output[output_key], expected)):
                            key = field, application, cuda_repeat, i
                            a, b = val(apple), val(reference)
                            finite = math.isfinite(a) and math.isfinite(b)
                            atol, rtol = bounds[field]
                            limit = atol + rtol * abs(b)
                            passed = finite and abs(a - b) <= limit
                            counts['compared_components'] += 1
                            counts['finite_components'] += finite
                            counts['raw_differences'] += apple != reference
                            counts['failed_components'] += not passed
                            predicted = prediction.get(key, {}).get('model_bits', reference)
                            counts['cpu_model_output_words_compared'] += 1
                            counts['cpu_model_output_word_mismatches'] += apple != predicted
                            declared = declared_diffs.get(key)
                            if apple != reference or not finite:
                                if not declared or declared['appleBits'] != apple or declared['cudaBits'] != reference or declared['withinPolicy'] != passed:
                                    raise ValueError('Raw evidence differs from comparator discrepancy record')
                            elif declared is not None:
                                raise ValueError('Spurious comparator difference')
                            if not passed:
                                model_difference = prediction.get(key)
                                if not model_difference or model_difference['model_bits'] != apple:
                                    raise ValueError('Failed-component arithmetic model not verified')
                                w, h = source['width'], source['height']
                                records.append(dict(case=case['name'], apple_repeat=apple_repeat,
                                    cuda_repeat=cuda_repeat, field=field, application=application,
                                    index=i, row=i // w, column=i % w, width=w, height=h,
                                    border=i // w in (0, h-1) or i % w in (0, w-1),
                                    apple_bits=apple, cuda_bits=reference, absolute_error=abs(a-b),
                                    original_bound=limit, error_over_bound=abs(a-b)/limit,
                                    cpu_predicted_any_serial_order_within_policy=model_difference['any_serial_order_within_policy']))
        if counts['failed_components'] != report['failures'] or counts['raw_differences'] != report['rawBitDifferences'] or counts['finite_components'] != report['finiteComponents']:
            raise ValueError('Recomputed component counts disagree with parent comparator')
        statistics.append(dict(counts))
        failures.extend(records)
    baseline = read(BASELINE)
    previous, current = failure_keys(baseline), failure_keys(reports[0])
    transitions = dict(resolved=len(previous-current), still_failed=len(previous&current), newly_failed=len(current-previous),
                       new_failures_by_case=dict(sorted(collections.Counter(k[0] for k in current-previous).items())))
    one_repeat = [r for r in failures if r['apple_repeat'] == 1]
    by_case = []
    for name in sorted({r['case'] for r in one_repeat}):
        group = [r for r in one_repeat if r['case'] == name]
        by_case.append(dict(name=name, failed_components=len(group),
            cpu_predicted_not_any_serial_order=sum(not r['cpu_predicted_any_serial_order_within_policy'] for r in group),
            indices=sorted({r['index'] for r in group}),
            rows=dict(sorted(collections.Counter(r['row'] for r in group).items())),
            columns=dict(sorted(collections.Counter(r['column'] for r in group).items())),
            worst_error_over_bound=max(r['error_over_bound'] for r in group)))
    raw_repeat_differences = []
    for a, b in zip(reports[0]['cases'], reports[1]['cases']):
        if a['name'] != b['name'] or len(a.get('outputs', [])) != len(b.get('outputs', [])):
            raise ValueError('Apple repeat coverage differs')
        for x, y in zip(a.get('outputs', []), b.get('outputs', [])):
            for field, key in FIELD_KEYS.items():
                for i, (left, right) in enumerate(zip(x[key], y[key])):
                    if left != right:
                        raw_repeat_differences.append(dict(case=a['name'], application=x['application'], field=field, index=i, first_bits=left, second_bits=right))
    summary = dict(authority='ACTUAL Apple full public Foundation vs both ACTUAL immutable pinned CUDA repeats',
        gpu_slot_released=True, live_owned_child_processes=[], request_sha256=release['request_sha256'],
        elapsed_seconds=release['elapsed_seconds'], repeats=[dict(apple_repeat=i+1, **s) for i, s in enumerate(statistics)],
        primary_cuda_qualified=False, original_cuda_tolerances_unchanged=True,
        independent_math_role='Separate independent diagnostic; original numeric bounds/results remain unchanged',
        baseline_failures=baseline['failures'], candidate_failures_each=reports[0]['failures'],
        transitions_per_apple_repeat=transitions, failed_cases=len(by_case),
        failure_fields=dict(collections.Counter(r['field'] for r in one_repeat)),
        failures_on_border=sum(r['border'] for r in one_repeat),
        cpu_model_serial_order_classification=dict(
            authority='CPU enumeration using predicted local contributions; all public output words now match actual Apple exactly; not direct measurement of every local contribution or CUDA scheduling',
            unexplained_by_any_enumerated_order=sum(not r['cpu_predicted_any_serial_order_within_policy'] for r in one_repeat),
            compatible_with_some_enumerated_order=sum(r['cpu_predicted_any_serial_order_within_policy'] for r in one_repeat)),
        apple_raw_repeat_differences=len(raw_repeat_differences), entire_reports_byte_identical=sha(attempt/'apple-full-repeat-1.json')==sha(attempt/'apple-full-repeat-2.json'),
        ordinary_case_failures=sum(c.get('failures',0) for c in reports[0]['cases'] if c['name'].startswith('ordinary')),
        diagnostics_failures=sum(r['field']=='diagnostic' for r in one_repeat),
        explicit_api_gaps=reports[0]['explicitCoverageGaps'], refusals_each=reports[0]['refusals'],
        test_count_correction={'cpu-static-tests.log':8,'cpu-static-tests-v2.log':10,'HANDOFF_10_refers_to':'cpu-static-tests-v2.log','no_test_run_to_change_count':True})
    dump(out/'summary.json',summary)
    dump(out/'failure-topology.json',by_case)
    dump(out/'failed-components.json',failures)
    dump(out/'repeat-differences.json',raw_repeat_differences)
    inputs=[BASELINE, attempt/'gpu-slot-release.json', HERE/'prepared/request.json', HERE/'acceptance-policy.json',
            ROOT/'audit-20260921-v3/candidate-audit.json', ROOT/'audit-20260921-v3/independent-intervals.json',
            HERE/'cpu-static-tests.log', HERE/'cpu-static-tests-v2.log', Path(__file__)]
    inputs += list(attempt.glob('apple-full-repeat-*.json')) + [CAPTURE/f'run-{i}.json' for i in (1,2)]
    dump(out/'manifest.json',dict(inputs={str(p):sha(p) for p in inputs},
         files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    analyze(parser.parse_args().out)
