#!/usr/bin/env python3
"""Offline, append-only analysis of the single granted contribution capture.

Raw CUDA words remain authority; CPU accumulation permutations are only a
compatibility test, never a CUDA scheduler trace. No subprocess/device APIs.
"""
import collections
import datetime
import hashlib
import itertools
import json
import math
import re
import struct
import sys
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
P = H / 'prepared-v4'
A = P / 'attempt'
OLD = Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
APPLE = H.parent / 'inline-atomic-v3/prepared-v1/attempt/inline_atomic-repeat-1.json'
EXPECTED = '6e732dd40f7de4d7db5a60b812e1641543d01cd669d67c31a58faf0a1b246871'
sys.path.insert(0, str(H.parent / 'source-ops-v2'))
from site_model import SiteOps, ROLES, sample, gradients, bits, value, add


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def verify_manifest(p):
    m = read(p)
    for key in ('files', 'inputs'):
        for name, digest in m.get(key, {}).items():
            path = Path(name)
            if not path.is_absolute():
                path = p.parent / path
            if sha(path) != digest:
                raise ValueError('Immutable manifest mismatch: ' + str(path))


IDENT = re.compile(r'00000000_9_oracle_cu_[0-9a-f]{8}_[0-9]{4}')


def normalize_identifier(text):
    # Only this exact generated symbol token is normalized. Neither raw file
    # nor any opcode, register, constant, instruction order or bytes is edited.
    tokens = sorted(set(IDENT.findall(text)))
    if len(tokens) != 1:
        raise ValueError('Expected one generated NVRTC identifier')
    return IDENT.sub('CAPTURE_IDENTIFIER', text), tokens[0], text.count(tokens[0])


def elf_text_sections(path):
    b = path.read_bytes()
    if b[:6] != b'\x7fELF\x02\x01' or len(b) < 64:
        raise ValueError('Expected bounded ELF64 little-endian CUBIN')
    h = struct.unpack_from('<16sHHIQQQIHHHHHH', b)
    offset, size, count, strings = h[6], h[11], h[12], h[13]
    if size != 64 or not 0 < count < 1024 or strings >= count or offset + size * count > len(b):
        raise ValueError('CUBIN section bounds')
    sh = [struct.unpack_from('<IIQQQQIIQQ', b, offset + i * size) for i in range(count)]
    name_section = sh[strings]
    table = b[name_section[4]:name_section[4] + name_section[5]]
    out = {}
    for row in sh:
        if row[0] >= len(table):
            raise ValueError('CUBIN name bounds')
        name = table[row[0]:].split(b'\0', 1)[0].decode('ascii')
        if name.startswith('.text.'):
            if row[4] + row[5] > len(b):
                raise ValueError('CUBIN text bounds')
            key = IDENT.sub('CAPTURE_IDENTIFIER', name)
            if key in out:
                raise ValueError('Duplicate normalized CUBIN function')
            out[key] = (name, b[row[4]:row[4] + row[5]])
    if len(out) != 6:
        raise ValueError('Expected exactly six CUDA entry text sections')
    return out


def sum_words(seed, words):
    v = value(seed)
    for word in words:
        v = add(v, value(word))
    return bits(v)


def field_words(c, field, old=False):
    if field == 'diagnostic':
        return c['finals_bits'][:5]
    if field == 'loss':
        return c['loss_bits']
    return c[('first_grad_' if old else 'grad_') + field + '_bits']


def run():
    out = H / 'analysis-v2'
    if out.exists():
        raise ValueError('Analysis output already exists; preserve it')
    if sha(P / 'request.json') != EXPECTED:
        raise ValueError('Request drift')
    for p in (P / 'manifest.json', A / 'manifest.json', OLD / 'manifest.json', H / 'delivery-manifest.json'):
        verify_manifest(p)
    req, raw, release = read(P / 'request.json'), read(A / 'raw-remote-result.json'), read(A / 'gpu-slot-release.json')
    if not release['slot_released'] or not raw['supervisor_child_completed']:
        raise ValueError('No proved release')
    runs = [read(A / f'run-{i}.json') for i in (1, 2)]
    old = [{c['name']: c for c in read(OLD / f'run-{i}.json')} for i in (1, 2)]
    apple = {c['name']: c for c in read(APPLE)['cases']}
    prediction = {c['case']: c for c in read(P / 'cpu-predictions-NOT-CUDA.json')}
    policy = req['analysis_policy']['primary_policy']['primary']['tolerances']
    out.mkdir()

    # Full old/new file hashes are preserved even when compiler symbol names
    # differ. Verify instruction text and exact .text bytes separately.
    ptx_a, token_a, count_a = normalize_identifier((OLD / 'compiled.ptx').read_text())
    ptx_b, token_b, count_b = normalize_identifier((A / 'compiled.ptx').read_text())
    text_a, text_b = elf_text_sections(OLD / 'compiled.cubin'), elf_text_sections(A / 'compiled.cubin')
    if text_a.keys() != text_b.keys():
        raise ValueError('CUDA entry inventory changed')
    sections = [dict(entry=k, old_name=text_a[k][0], new_name=text_b[k][0],
        old_sha256=hashlib.sha256(text_a[k][1]).hexdigest(), new_sha256=hashlib.sha256(text_b[k][1]).hexdigest(),
        bytes=len(text_b[k][1]), byte_identical=text_a[k][1] == text_b[k][1]) for k in sorted(text_a)]
    provenance = dict(source_sha256=req['source']['sha256'], pinned_ref=req['pinned_ref'],
        old_ptx_sha256=sha(OLD / 'compiled.ptx'), new_ptx_sha256=sha(A / 'compiled.ptx'),
        old_cubin_sha256=sha(OLD / 'compiled.cubin'), new_cubin_sha256=sha(A / 'compiled.cubin'),
        generated_identifier_old=token_a, generated_identifier_new=token_b, occurrences=[count_a, count_b],
        ptx_identical_after_only_generated_identifier_normalization=ptx_a == ptx_b,
        normalized_ptx_sha256=hashlib.sha256(ptx_b.encode()).hexdigest(), text_sections=sections,
        source_unchanged=req['source'] == read(OLD / 'request.json')['source'],
        caveat='Full PTX/CUBIN hashes differ and remain recorded. Generated symbol identity normalization is analysis only; raw compiler artifacts are unchanged.')
    save(out / 'compiler-code-audit.json', provenance)

    local_rows, topology = [], collections.defaultdict(collections.Counter)
    for repeat, run_cases in enumerate(runs, 1):
        for c in run_cases:
            if c['route'] != 1:
                continue
            base_name = c['name'].split('__isolated_')[0]
            pred = prediction[c['name']]
            n = c['width'] * c['height']
            center_normal = [c['grad_normal_bits'][ch * n + c['isolate_center']] for ch in range(3)]
            if not pred['modeled_active']:
                # Nonzero output disproves this CPU inactivity prediction;
                # all-zero output alone is not a proof of kernel inactivity.
                nonzero = any(w & 0x7fffffff for f in ('normal', 'depth', 'alpha') for w in c['grad_' + f + '_bits'])
                topology[base_name]['predicted_inactive_cases'] += 1
                topology[base_name]['predicted_inactive_nonzero_outputs'] += nonzero
            for field in ('depth', 'alpha'):
                for at, want in pred['predicted_isolated_' + field].items():
                    i = int(at)
                    got = c['grad_' + field + '_bits'][i]
                    topology[base_name]['local_words_compared'] += 1
                    topology[base_name]['local_words_differing'] += got != want
                    local_rows.append(dict(repeat=repeat, case=c['name'], center=c['isolate_center'], field=field, index=i,
                        cuda_bits=got, cpu_bits=want, bit_equal=got == want, cuda_hex=f'0x{got:08x}', cpu_hex=f'0x{want:08x}',
                        absolute_error=abs(value(got) - value(want)), center_normal_bits=center_normal))
    save(out / 'all-local-comparisons.json', local_rows)
    save(out / 'local-topology.json', dict(topology))

    # Include all five original primary field classes, not just adjoints.
    baseline_rows, primary_checks = [], 0
    for repeat, run_cases in enumerate(runs, 1):
        for c in run_cases:
            if c['route'] != 0:
                continue
            for old_repeat, old_cases in enumerate(old, 1):
                for field in ('normal', 'depth', 'alpha', 'loss', 'diagnostic'):
                    at, rt = policy['diagnostics' if field == 'diagnostic' else field]
                    now, then = field_words(c, field), field_words(old_cases[c['name']], field, True)
                    if len(now) != len(then):
                        raise ValueError('Baseline field extent drift')
                    for i, (got, want) in enumerate(zip(now, then)):
                        primary_checks += 1
                        a, b = value(got), value(want)
                        within = math.isfinite(a) and math.isfinite(b) and abs(a - b) <= at + rt * abs(b)
                        if got != want or not within:
                            baseline_rows.append(dict(repeat=repeat, old_repeat=old_repeat, case=c['name'], field=field, index=i,
                                actual_bits=got, old_bits=want, original_bound=at + rt * abs(b), absolute_error=abs(a - b), within_original_bound=within))
    save(out / 'all-primary-baseline-differences.json', baseline_rows)

    # Per selected receiver, use actual isolated CUDA terms, not CPU terms.
    # Test all <=24 addition permutations. This observes compatibility only:
    # the zero-seeded atomics are not a trace of full-scene concurrent atomics.
    recombinations = []
    for repeat, run_cases in enumerate(runs, 1):
        by = {c['name']: c for c in run_cases}
        for selection in req['selection']:
            name = selection['case']
            base = by[name]
            n, w = base['width'] * base['height'], base['width']
            for receiver in selection['receivers']:
                potential = [receiver - 1, receiver + 1, receiver - w, receiver + w]
                centers = [i for i in potential if 0 <= i < n]
                if not set(centers) <= set(selection['centers']):
                    raise ValueError('Missing geometric contributor')
                for field in ('depth', 'alpha'):
                    terms = [by[name + '__isolated_' + str(i)]['grad_' + field + '_bits'][receiver] for i in centers]
                    seed = base['seed_' + field + '_bits'][receiver]
                    possible = collections.defaultdict(list)
                    for perm in itertools.permutations(range(len(centers))):
                        word = sum_words(seed, [terms[i] for i in perm])
                        possible[word].append([centers[i] for i in perm])
                    got = base['grad_' + field + '_bits'][receiver]
                    apple_word = apple[name]['outputs'][0][field + 'Bits'][receiver]
                    cpu_terms = [prediction[name + '__isolated_' + str(i)]['predicted_isolated_' + field][str(receiver)] for i in centers]
                    cpu_possible = {sum_words(seed, p) for p in itertools.permutations(cpu_terms)}
                    at, rt = policy[field]
                    orig = [c[name]['first_grad_' + field + '_bits'][receiver] for c in old]
                    recombinations.append(dict(repeat=repeat, case=name, field=field, receiver=receiver, seed_bits=seed,
                        centers=centers, actual_isolated_term_bits=terms, cpu_model_term_bits=cpu_terms,
                        all_local_terms_bit_equal=terms == cpu_terms, actual_cuda_full_bits=got, apple_full_bits=apple_word,
                        original_cuda_bits=orig, possible_sums=[dict(bits=k, orders=v) for k, v in sorted(possible.items())],
                        fresh_cuda_exactly_obtainable=got in possible, original_cuda_exactly_obtainable=[v in possible for v in orig],
                        apple_exactly_obtainable=apple_word in possible, model_terms_fresh_cuda_exactly_obtainable=got in cpu_possible,
                        source_direction_sum_bits=sum_words(seed, terms),
                        apple_outside_fresh_cuda_bound=abs(value(apple_word) - value(got)) > at + rt * abs(value(got)),
                        scheduler_proof=False))
    save(out / 'actual-term-recombinations.json', recombinations)

    # A single source-grounded diagnostic change, not a fit or production
    # proposal: PTX norms/dots use x/y FMA then z FMA (ray z==1 reduces to add).
    # RN reciprocal and RN sqrt remain explicit approximations to CUDA approx
    # instructions, so neither model is CUDA authority.
    hypotheses = []
    for dot_mode in (0, 1):
        differences, compared = [], 0
        for c in runs[0]:
            if c['route'] != 1:
                continue
            op = SiteOps(ROLES, dot_mode)
            s = sample(c, c['isolate_center'], op)
            if s is None:
                continue
            g = gradients(s, value(c['finals_bits'][4]), op)
            for field, key in (('depth', 'gd'), ('alpha', 'ga')):
                for j, i in enumerate(s['nb']):
                    got, want = bits(add(0, g[key][j])), c['grad_' + field + '_bits'][i]
                    compared += 1
                    if got != want:
                        differences.append(dict(case=c['name'], field=field, index=i, cpu_bits=got, cuda_bits=want))
        hypotheses.append(dict(dot_mode=dot_mode, compared_active_words=compared, raw_differences=len(differences),
            differences=differences, authority='CPU operation hypothesis against actual CUDA. No production patch; not a device observation of intermediate registers.'))
    save(out / 'ptx-dot-cpu-hypotheses.json', hypotheses)

    diff = read(A / 'repeat-differences.json')
    unique_repeat = {(r['case'], r['field'].replace('first_', ''), r['index']) for r in diff}
    claim_time = datetime.datetime.fromisoformat(read(A / 'claim.json')['started_at'])
    release_time = datetime.datetime.fromisoformat(release['device_phase_finished_at_utc'])
    summary = dict(actual_cuda_executed=True, request_sha256=EXPECTED, primary_cuda_bounds_unchanged=True,
        independent_math_remains_separate=True, gpu_slot_released=True, release=str(A / 'gpu-slot-release.json'),
        elapsed_claim_to_release_seconds=(release_time - claim_time).total_seconds(),
        cases_per_repeat=len(runs[0]), repeats=len(runs), launch_counts=[sum(len(c['launches']) for c in run_cases) for run_cases in runs],
        peak_owned_device_payload_bytes=raw['peak_owned_device_payload_bytes'], downloaded_bytes=raw['downloaded_bytes_this_run'],
        structural_passed=read(A / 'summary.json')['structural_passed'],
        local_words_compared=len(local_rows), local_word_differences=sum(not c['bit_equal'] for c in local_rows),
        unique_local_word_differences=len({(c['case'], c['field'], c['index']) for c in local_rows if not c['bit_equal']}),
        primary_baseline_checks=primary_checks, primary_baseline_raw_differences=len(baseline_rows),
        primary_baseline_failures=sum(not r['within_original_bound'] for r in baseline_rows),
        repeat_raw_array_differences=len(diff), repeat_unique_output_differences=len(unique_repeat),
        repeat_isolated_differences=sum('__isolated_' in r['case'] for r in diff), normalization_changes=read(A / 'summary.json')['normalization_changes'],
        receiver_field_comparisons=len(recombinations), fresh_cuda_not_obtainable=sum(not r['fresh_cuda_exactly_obtainable'] for r in recombinations),
        old_cuda_not_obtainable=sum(not v for r in recombinations for v in r['original_cuda_exactly_obtainable']),
        model_terms_fresh_cuda_not_obtainable=sum(not r['model_terms_fresh_cuda_exactly_obtainable'] for r in recombinations),
        sampled_failing_apple_comparisons=sum(r['apple_outside_fresh_cuda_bound'] for r in recombinations),
        sampled_failing_apple_all_terms_equal=sum(r['apple_outside_fresh_cuda_bound'] and r['all_local_terms_bit_equal'] for r in recombinations),
        ptx_identical_after_symbol_identity_normalization=ptx_a == ptx_b,
        cubin_text_all_byte_identical=all(r['byte_identical'] for r in sections),
        scheduler_proof=False, new_apple_execution=False, full_trainer_parity=False,
        conclusion='The sampled local arithmetic is not universally bit-exact. Use actual captured contributions to distinguish arithmetic from compatible addition orders; no order fit proves CUDA scheduling or fixes the full Apple gate.')
    save(out / 'summary.json', summary)
    inputs = [Path(__file__), P / 'request.json', P / 'cpu-predictions-NOT-CUDA.json', A / 'manifest.json', A / 'raw-remote-result.json',
              A / 'run-1.json', A / 'run-2.json', A / 'compiled.ptx', A / 'compiled.cubin', OLD / 'manifest.json', OLD / 'compiled.ptx',
              OLD / 'compiled.cubin', OLD / 'run-1.json', OLD / 'run-2.json', APPLE,
              H.parent / 'source-ops-v2/site_model.py', H.parent / 'arithmetic_model.py']
    save(out / 'manifest.json', dict(inputs={str(p): sha(p) for p in inputs}, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run()
