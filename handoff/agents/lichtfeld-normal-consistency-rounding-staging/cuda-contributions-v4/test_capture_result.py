#!/usr/bin/env python3
"""Offline post-capture proof checks. No subprocess, transport or device API."""
import collections
import hashlib
import itertools
import json
import math
import struct
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
import analyze_capture_v2 as analysis
from audit_capture_v2 import check_case

H, P, A, OLD = analysis.H, analysis.P, analysis.A, analysis.OLD
O = H / 'analysis-v2'
read, sha = analysis.read, analysis.sha


def f32(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def fold(seed, words):
    # Independently implemented binary32 addition for these captured finite,
    # normal-valued terms. Check that domain explicitly rather than assuming
    # this helper is a general CUDA FTZ/NaN arithmetic emulator.
    acc = seed
    for word in words:
        for v in (acc, word):
            assert v & 0x7f800000 not in (0x7f800000,)
            assert v & 0x7f800000 or not (v & 0x7fffffff)
        acc = struct.unpack('<I', struct.pack('<f', f32(acc) + f32(word)))[0]
    return acc


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = read(P / 'request.json')
        cls.raw = read(A / 'raw-remote-result.json')
        cls.runs = [read(A / f'run-{i}.json') for i in (1, 2)]

    def test_original_preparation_capture_analysis_hashes(self):
        self.assertEqual(sha(P / 'request.json'), analysis.EXPECTED)
        for path in (H / 'delivery-manifest.json', P / 'manifest.json', A / 'manifest.json',
                     OLD / 'manifest.json', O / 'manifest.json',
                     H.parent / 'inline-atomic-v3/result-delivery-manifest.json'):
            analysis.verify_manifest(path)
        for p, digest in self.request['local_admission_sha256'].items():
            self.assertEqual(sha(Path(p)), digest)

    def test_release_exact_limits_consumed_attempt(self):
        r = read(A / 'gpu-slot-release.json')
        self.assertTrue(r['slot_released'] and r['local_ssh_subprocess_reaped'])
        self.assertFalse(r['retry_planned'])
        self.assertTrue(self.raw['supervisor_child_completed'])
        self.assertFalse(self.raw['supervisor_child_timeout_killed'])
        self.assertEqual(self.raw['peak_owned_device_payload_bytes'], 46932)
        self.assertEqual(self.raw['downloaded_bytes_this_run'], 0)
        self.assertEqual([sum(len(c['launches']) for c in v) for v in self.runs], [208, 208])
        self.assertLess(read(O / 'summary.json')['elapsed_claim_to_release_seconds'], 117)
        # Existing one-shot directory remains consumed, including old prep
        # tests that described a pre-execution no-attempt state.
        self.assertTrue((A / 'claim.json').is_file())

    def test_exact_source_and_compiler_identity(self):
        old_req, old_raw = read(OLD / 'request.json'), read(OLD / 'raw-remote-result.json')
        self.assertEqual(self.request['source'], old_req['source'])
        self.assertEqual(self.request['numeric_policy'], old_req['numeric_policy'])
        self.assertEqual(self.request['packages'], old_req['packages'])
        self.assertEqual(self.raw['build']['nvrtc_version'], [12, 8])
        self.assertEqual(self.raw['build']['options'][:3], ['--std=c++20', '--gpu-architecture=sm_75', '--use_fast_math'])
        self.assertEqual([x['sha256'] for x in self.raw['build']['dlls']], [x['sha256'] for x in old_raw['build']['dlls']])
        self.assertEqual(self.raw['host']['driver']['device_name'], 'NVIDIA GeForce RTX 2080')

    def test_full_preflight_identity_rows_retained(self):
        p = read(A / 'preflight.json')
        self.assertTrue(p['idle_enough'])
        self.assertEqual(len(p['process_rows']), 2)
        by = {r['pid']: r for r in p['identities']}
        expected = {r'C:\Windows\System32\LogonUI.exe', r'C:\Windows\System32\dwm.exe'}
        self.assertEqual({r['reported_executable'] for r in p['process_rows']}, expected)
        for r in p['process_rows']:
            v = by[r['pid']]
            self.assertEqual(r['reported_executable'], v['process_image_path'])
            self.assertEqual(v['resolved_file_path'], '\\\\?\\' + r['reported_executable'])
            self.assertTrue(v['active'])
            self.assertEqual(v['creation_time_before'], v['creation_time_after'])
            self.assertEqual(len(v['file_sha256']), 64)

    def test_compiled_text_identity_without_artifact_hash_substitution(self):
        old_ptx = (OLD / 'compiled.ptx').read_text()
        new_ptx = (A / 'compiled.ptx').read_text()
        self.assertNotEqual(sha(OLD / 'compiled.ptx'), sha(A / 'compiled.ptx'))
        self.assertEqual(analysis.normalize_identifier(old_ptx)[0], analysis.normalize_identifier(new_ptx)[0])
        old, new = analysis.elf_text_sections(OLD / 'compiled.cubin'), analysis.elf_text_sections(A / 'compiled.cubin')
        self.assertEqual(old.keys(), new.keys())
        for k in old:
            self.assertEqual(old[k][1], new[k][1])

    def test_structural_guards_inputs_and_frozen_normalization(self):
        for run in self.runs:
            self.assertEqual(len(run), 97)
            for c, inp in zip(run, self.request['inputs']):
                self.assertEqual(check_case(c, inp, self.request), [])
                if c['route'] == 1:
                    self.assertEqual(c['finals_bits'], run[c['frozen_from_index']]['finals_bits'])
        self.assertEqual(read(A / 'summary.json')['normalization_changes'], 0)

    def test_raw_local_differences_not_waived(self):
        predictions = {c['case']: c for c in read(P / 'cpu-predictions-NOT-CUDA.json')}
        count, differences = 0, []
        for repeat, run in enumerate(self.runs, 1):
            for c in run:
                if c['route'] != 1:
                    continue
                for field in ('depth', 'alpha'):
                    for index, want in predictions[c['name']]['predicted_isolated_' + field].items():
                        count += 1
                        if c['grad_' + field + '_bits'][int(index)] != want:
                            differences.append((repeat, c['name'], field, int(index)))
        self.assertEqual(count, 1344)
        self.assertEqual(len(differences), 232)
        actual = read(A / 'local-model-differences.json')
        self.assertEqual(set(differences), {(r['repeat'], r['case'], r['field'], r['index']) for r in actual})
        self.assertEqual(len({r[1:] for r in differences}), 116)

    def test_all_primary_fields_keep_original_cuda_bounds(self):
        checks, raw_diff, fail = 0, 0, 0
        old = [{c['name']: c for c in read(OLD / f'run-{i}.json')} for i in (1, 2)]
        policy = self.request['analysis_policy']['primary_policy']['primary']['tolerances']
        for run in self.runs:
            for c in run:
                if c['route'] != 0:
                    continue
                for reference in old:
                    for field in ('normal', 'depth', 'alpha', 'loss', 'diagnostic'):
                        at, rt = policy['diagnostics' if field == 'diagnostic' else field]
                        x, y = analysis.field_words(c, field), analysis.field_words(reference[c['name']], field, True)
                        self.assertEqual(len(x), len(y))
                        for a, b in zip(x, y):
                            checks += 1
                            raw_diff += a != b
                            fail += not (math.isfinite(f32(a)) and math.isfinite(f32(b)) and abs(f32(a) - f32(b)) <= at + rt * abs(f32(b)))
        self.assertEqual((checks, raw_diff, fail), (37128, 28, 0))

    def test_repeat_differences_observed_not_fabricated_equality(self):
        differences = []
        for a, b in zip(*self.runs):
            for field in self.request['array_fields']:
                self.assertEqual(len(a[field]), len(b[field]))
                for i, (x, y) in enumerate(zip(a[field], b[field])):
                    if x != y:
                        differences.append((a['name'], field, i, x, y))
        self.assertEqual(len(differences), 16)
        self.assertEqual({r[0] for r in differences}, {'ordinary_w0_32x33'})
        self.assertEqual(len({(r[0], r[1].replace('first_', ''), r[2]) for r in differences}), 8)
        self.assertFalse(self.raw['repeat_equal'])

    def test_actual_term_recombination_is_only_compatibility(self):
        rows = read(O / 'actual-term-recombinations.json')
        self.assertEqual(len(rows), 88)
        failures = []
        for r in rows:
            possible = {fold(r['seed_bits'], terms) for terms in itertools.permutations(r['actual_isolated_term_bits'])}
            self.assertEqual(possible, {x['bits'] for x in r['possible_sums']})
            self.assertIn(r['actual_cuda_full_bits'], possible)
            self.assertTrue(all(x in possible for x in r['original_cuda_bits']))
            self.assertFalse(r['scheduler_proof'])
            if r['apple_outside_fresh_cuda_bound']:
                failures.append(r)
                self.assertEqual(r['actual_isolated_term_bits'], r['cpu_model_term_bits'])
        self.assertEqual(len(failures), 24)
        first = next(r for r in rows if r['case'] == 'small_depth_exact_seeded' and r['field'] == 'depth' and r['receiver'] == 20)
        self.assertEqual((first['actual_cuda_full_bits'], first['apple_full_bits']), (0xbca38000, 0xbca3a11d))
        self.assertEqual(first['source_direction_sum_bits'], first['apple_full_bits'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
