"""Offline audit/serialization. Raw CUDA observations are never rewritten."""
import json
import math
import struct
from normal_consistency_common import *
from normal_consistency_cpu import reference, possible_orders


def binary_fixture(cases):
    data = b'LFNCON01' + struct.pack('<I', len(cases))
    for c in cases:
        name = c['name'].encode()
        data += struct.pack('<I', len(name)) + name + words_bytes([c[k] for k in META])
        for field in ARRAYS:
            data += struct.pack('<I', len(c[field])) + words_bytes(c[field])
    if len(data) > 32 * 1024 * 1024: raise ValueError('Fixture byte budget')
    return data


def audit_case(c):
    errors = []
    def check(ok, message):
        if not ok: errors.append(message)
    n, g = c['height'] * c['width'], c['groups']
    check(g == (n + 255) // 256, 'group count')
    check(all(words == GUARDS for buf in c['guards'].values() for words in buf.values()), 'guard mutation')
    check(c['padding_words'] == [CANARY] * TAIL, 'workspace tail mutation')
    check(c['finals_bits'][5] == CANARY, 'unwritten sixth final slot')
    for field in ARRAYS:
        check(c['output_sha256'][field] == sha(words_bytes(c[field])), field + ' hash')
    for name in ('normal', 'depth', 'alpha', 'roi'):
        check(c['readonly_after'][name] == c[name + '_bits'], name + ' input mutation')
    expected_launches = 0 if c['wrapper_skip'] else c['applications'] * (2 if c['route'] == 1 else 4)
    check(len(c['launches']) == expected_launches, 'launch count')
    check(c['kernel_executed'] == bool(expected_launches), 'execution authority')
    check(c['workspace_after_words'] == c['finals_bits'] + c['loss_partial_words'] + c['padding_words'], 'workspace snapshot')
    if c['stats_authority']:
        check(c['loss_partial_words'][2*g:] == c['stats_partial_words'][2*g:], 'retained count/cos partial planes')
    else:
        check(c['stats_partial_words'] == [CANARY] * (6*g), 'unexecuted stats canaries')
        check(c['loss_partial_words'][2*g:] == [CANARY] * (4*g), 'unwritten frozen/skip partial planes')
    if not c['kernel_executed']:
        check(c['finals_bits'] == [CANARY]*6 and c['loss_bits'] == [CANARY], 'unexecuted finals/scalar')
        for name in ('normal', 'depth', 'alpha'):
            for prefix in ('grad_', 'first_grad_'):
                check(c[prefix+name+'_bits'] == c['seed_'+name+'_bits'], 'unexecuted seed preservation '+name)
    models = {}
    if c['kernel_executed']:
        for mode in ('double', 'fp32_gather', 'fp32_scatter'):
            model = {'authority': 'Independent CPU ' + mode + '; not CUDA evidence', 'fields': [], 'error': None}
            try:
                refs = reference(c, mode, c['finals_bits'] if c['route'] == 1 else None)['outputs']
                for field, wants in refs.items():
                    key = field.removeprefix('first_')
                    is_double = field.endswith('_words')
                    if is_double: key = 'double_partial_words'
                    atol, rtol = POLICY[key]
                    different, outside, maximum = [], [], 0.
                    for index, want in enumerate(wants):
                        actual_word = c[field][2*index:2*index+2] if is_double else c[field][index]
                        got = double_value(actual_word) if is_double else value(actual_word)
                        rounded = double_words(want) if is_double else bits(want)
                        row = dict(index=index, actual_word=actual_word, reference_rounded_word=rounded,
                                   reference_binary64=repr(want))
                        if actual_word != rounded: different.append(row)
                        finite = math.isfinite(got) and math.isfinite(want)
                        if finite:
                            error = abs(got-want); maximum = max(maximum, error)
                            passed = error <= atol + rtol * abs(want)
                        else: passed = False
                        if not passed: outside.append(row)
                    model['fields'].append(dict(field=field, rounded_bit_differences=different,
                                               outside_policy=outside, max_finite_abs_error=maximum))
            except (ValueError, OverflowError, ZeroDivisionError, ArithmeticError) as exc:
                model['error'] = type(exc).__name__ + ': ' + str(exc)
            model['finite_policy_passed'] = model['error'] is None and not any(x['outside_policy'] for x in model['fields'])
            models[mode] = model
    return dict(name=c['name'], structural_passed=not errors, structural_errors=errors, cpu_models=models,
                finite_policy_passed=bool(models) and models['double']['finite_policy_passed'])


def repeat_differences(runs):
    rows = []
    if len(runs) != 2: return {'complete_repeats': False, 'differences': []}
    if len(runs[0]) != len(runs[1]): raise ValueError('Repeat case count')
    for a, b in zip(*runs):
        if a['name'] != b['name']: raise ValueError('Repeat case identity')
        for field in ARRAYS + ('workspace_after_words', 'padding_words'):
            if len(a[field]) != len(b[field]): raise ValueError('Repeat array extent')
            diffs = [dict(index=i, run1_word=x, run2_word=y) for i, (x, y) in enumerate(zip(a[field], b[field])) if x != y]
            if diffs: rows.append(dict(case=a['name'], field=field, raw_word_differences=diffs))
    return dict(complete_repeats=True, raw_arrays_equal=not rows, differences=rows,
                authority='Actual atomic nondeterminism retained. Differing words are observations, not structural failure or tolerance waiver.')


def cancellation_report(runs):
    report = []
    for repeat, run in enumerate(runs, 1):
        by = {c['name']: c for c in run}; c = by['small_depth_exact_seeded']
        models = {mode: reference(c, mode) for mode in ('double', 'decimal', 'fp32_gather', 'fp32_scatter')}
        rows = []
        for pixel in (14, 63, 64, 65, 66, 67, 68, 69):
            rows.append(dict(pixel=pixel, actual_grad_depth_bits=c['grad_depth_bits'][pixel],
                             actual_grad_depth=repr(value(c['grad_depth_bits'][pixel])),
                             models={mode: dict(value=repr(m['outputs']['grad_depth_bits'][pixel]),
                                                rounded_bits=bits(m['outputs']['grad_depth_bits'][pixel]),
                                                per_center_terms=[dict(center=i, value=str(v), rounded_bits=bits(float(v))) for i,v in m['depth_terms'][pixel]])
                                     for mode, m in models.items()}))
        # The border center2 is inactive. Single-active-center normal masking
        # leaves geometry unchanged, but uses authored frozen CUDA normalization.
        centers = (13, 15, 26)
        terms = [by['small_depth_isolated_center_' + str(i)]['grad_depth_bits'][14] for i in centers]
        possibilities = possible_orders(c['seed_depth_bits'][14], terms)
        report.append(dict(repeat=repeat, rows=rows, isolated_centers=list(centers),
            actual_isolated_grad_depth14_bits=terms, fp32_serial_orders=possibilities,
            actual_depth14_in_isolated_order_set=c['grad_depth_bits'][14] in {x['result_bits'] for x in possibilities},
            caveats=['Isolated contributor cases execute the same source grad template with actual baseline finals, but authored normal masking/control.',
                     'A zero initialized atomic destination does not retain the sign of a zero contribution.',
                     'CPU separate operations are not CUDA FMA/approximate arithmetic. Order enumeration is not a measured CUDA schedule.',
                     'The coordinator Mac failure log has printed decimals only; no raw Mac bits are asserted here.']))
    return report


def finalize(folder, request, result):
    (folder/'raw-remote-result.json').write_bytes(canonical(result)+b'\n')
    build = result.get('build', {})
    if build:
        import base64
        for ext, rec in build.get('artifacts', {}).items():
            data = base64.b64decode(rec['base64'], validate=True)
            if sha(data) != rec['sha256']: raise ValueError('Compiler artifact hash mismatch')
            (folder/('compiled.'+ext)).write_bytes(data)
        (folder/'compiler.log').write_text(build.get('compiler_log', ''))
        (folder/'compiler-provenance.json').write_bytes(canonical(dict(
            flags=build.get('options'), flags_sha256=sha(canonical(build.get('options'))),
            compiler_log_sha256=sha(build.get('compiler_log','').encode()),
            libraries=build.get('dlls'), driver=result.get('host',{}).get('driver'),
            nvrtc_version=build.get('nvrtc_version')))+b'\n')
    runs = result.get('runs', [])
    summary = dict(status=result.get('status'), cuda_executed=any(c['kernel_executed'] for run in runs for c in run),
                   apple_executed=False, full_trainer_parity=False, repeats_received=len(runs),
                   request_sha256=sha((folder/'request.json').read_bytes()), source_sha256=request['source']['sha256'],
                   numeric_policy_sha256=sha(canonical(POLICY)))
    if runs:
        audits=[]
        for i, run in enumerate(runs,1):
            (folder/f'run-{i}.json').write_bytes(canonical(run)+b'\n')
            data=binary_fixture(run); (folder/f'fixtures-run-{i}.bin').write_bytes(data)
            audits.append([audit_case(c) for c in run])
        differences=repeat_differences(runs)
        (folder/'repeat-differences.json').write_bytes(canonical(differences)+b'\n')
        (folder/'numeric-observations.json').write_bytes(canonical(dict(policy=POLICY,runs=audits))+b'\n')
        (folder/'cancellation-observations.json').write_bytes(canonical(cancellation_report(runs))+b'\n')
        data=(folder/'fixtures-run-1.bin').read_bytes()
        binding='''// Actual CUDA capture binding; preserve both repeats and all discrepancies.
#pragma once
#include "mac_normal_consistency_cuda_fixture.hpp"
namespace mac_normal_consistency_cuda_fixture {
inline constexpr const char* captured_binary = "BINARY";
inline constexpr const char* captured_sha256 = "SHA";
inline constexpr std::uint64_t captured_fnv64 = FNVull;
inline auto load_captured() {return load(captured_binary,captured_fnv64);}
}
'''.replace('BINARY',str(folder/'fixtures-run-1.bin')).replace('SHA',sha(data)).replace('FNV',str(fnv64(data)))
        (folder/'capture_binding.hpp').write_text(binding)
        summary.update(status='actual_cuda_captured_discrepancies_preserved',cases=len(runs[0]),
            kernel_cases=sum(c['kernel_executed'] for c in runs[0]),
            launches_per_repeat=[sum(len(c['launches']) for c in run) for run in runs],
            structural_passed=all(a['structural_passed'] for run in audits for a in run),
            repeat_equal=differences['raw_arrays_equal'],repeat_sha256=result['repeat_sha256'],
            numeric_discrepancy_cases=[[a['name'] for c,a in zip(run,ar) if c['kernel_executed'] and not a['finite_policy_passed']] for run,ar in zip(runs,audits)],
            fixture_sha256=sha(data),fixture_fnv64=fnv64(data),fixture_path=str(folder/'fixtures-run-1.bin'))
    (folder/'summary.json').write_bytes(canonical(summary)+b'\n');manifest(folder)
    return summary
