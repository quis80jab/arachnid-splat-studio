"""CPU/static checks only; never execute a Vulkan-linked binary."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import full_foundation_probe as probe

PREPARED = probe.HERE / 'prepared'
REQUEST_SHA = 'd9c4236cf2ef20569123d9472536f068987fc802170814bc294f31f6de0758ba'


class PreparationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = probe.admit(PREPARED / 'request.json', REQUEST_SHA)

    def test_original_primary_bounds_and_exact_user_choice(self):
        policy = self.request['policy']
        self.assertEqual(policy['exact_user_choice'], 'Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.')
        old = json.loads((probe.ROOT / 'audit-20260921-v3/candidate-audit.json').read_text())
        want = dict(old['frozen_cuda_policy'])
        want['diagnostics'] = want.pop('diagnostic')
        self.assertEqual(policy['primary']['tolerances'], want)
        self.assertTrue(policy['primary']['requires_zero_failed_checks_for_qualification'])
        self.assertFalse(policy['primary']['case_specific_tolerances'])

    def test_independent_math_stays_independent(self):
        policy = self.request['policy']['independent_diagnostic']
        self.assertEqual(policy['original_native_failed_checks'], 144)
        self.assertTrue(policy['original_bounds_and_results_preserved'])
        self.assertTrue(policy['does_not_become_cuda_reference'])
        old = json.loads((probe.ROOT / 'audit-20260921-v3/summary.json').read_text())
        self.assertEqual(old['disjoint_interval_count'], 556)
        self.assertEqual(old['model_summary']['candidate_tangent_fma_rn']['outside_policy'], 1668)
        self.assertGreater(policy['witness_gap'], 3e-5)

    def test_only_tangent_source_changes(self):
        _, base, candidate = probe.source_audit()
        self.assertEqual(candidate, (PREPARED / 'source/normal_consistency.slang').read_text())
        self.assertNotEqual(base, candidate)
        patch = (PREPARED / 'candidate-only.patch').read_text()
        self.assertNotIn('normal_prior_depth', patch)
        self.assertNotIn('+float dot3', patch)
        self.assertEqual(probe.sha(PREPARED / 'parent-comparator'), probe.BINARY_SHA)

    def test_all_five_shaders_valid_and_only_two_have_fma(self):
        audit = json.loads((PREPARED / 'source-audit.json').read_text())
        self.assertFalse(audit['gpu_executed'])
        self.assertEqual([r['stage'] for r in audit['shader_checks']], list(probe.STAGES))
        for row in audit['shader_checks']:
            self.assertEqual(row['validation_exit'], 0)
            self.assertEqual(row['explicit_fma_count'], 6 if row['stage'] in ('stats', 'gradient') else 0)
            self.assertEqual(probe.sha(PREPARED / 'shaders' / ('normal_consistency_' + row['stage'] + '.spv')), row['sha256'])

    def test_admission_rejects_wrong_identity_before_any_child(self):
        with mock.patch.object(probe.subprocess, 'Popen') as child:
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                probe.admit(PREPARED / 'request.json', '0' * 64)
            child.assert_not_called()

    def test_refused_attempt_releases_and_cannot_retry(self):
        # Authored CPU mock, removed at test end; never actual device evidence.
        with tempfile.TemporaryDirectory(prefix='cpu-mock-', dir=probe.HERE) as name:
            request = Path(name) / 'request.json'
            request.write_text('{}')
            with mock.patch.object(probe.subprocess, 'Popen') as child:
                with self.assertRaises(SystemExit):
                    probe.execute(request, '0' * 64)
                child.assert_not_called()
                release = json.loads((Path(name) / 'attempt/gpu-slot-release.json').read_text())
                self.assertFalse(release['gpu_started'])
                self.assertTrue(release['gpu_slot_released'])
                self.assertEqual(release['live_owned_child_processes'], [])
                with self.assertRaises(FileExistsError):
                    probe.execute(request, '0' * 64)

    def test_one_predeclared_repeat_no_adaptive_variant(self):
        self.assertEqual(self.request['limits']['apple_repeats'], 2)
        self.assertEqual(self.request['limits']['device_seconds_total'], 30)
        self.assertEqual(self.request['limits']['attempts'], 1)
        self.assertEqual(self.request['command'], probe.command(PREPARED))
        self.assertFalse(self.request['gpu_executed'])
        self.assertFalse(self.request['remote_executed'])

    def test_numeric_failure_is_retained_through_designed_repeat(self):
        # CPU mock of process completion; no binary is launched.
        with tempfile.TemporaryDirectory(prefix='cpu-mock-', dir=probe.HERE) as name:
            request = Path(name) / 'request.json'
            request.write_text('{}')
            contract = dict(self.request, command=['MOCK', '--report', '{REPORT}'])
            def child(args, **unused):
                probe.write(Path(args[-1]), {'schema': 'apple-cuda-normal-consistency-comparison-v1',
                            'checks': 10, 'failures': 2, 'tolerances': contract['policy']['primary']['tolerances']})
                return SimpleNamespace(pid=12345, poll=lambda: 1, wait=lambda: 1)
            with mock.patch.object(probe, 'admit', return_value=contract), mock.patch.object(probe.subprocess, 'Popen', side_effect=child) as spawn:
                probe.execute(request, 'mock')
                self.assertEqual(spawn.call_count, 2)
            result = json.loads((Path(name) / 'attempt/gpu-slot-release.json').read_text())
            self.assertTrue(result['completed'])
            self.assertFalse(result['primary_cuda_qualified'])
            self.assertEqual([r['failures'] for r in result['runs']], [2, 2])

    def test_timeout_reaps_only_owned_child_and_stops_repeat(self):
        with tempfile.TemporaryDirectory(prefix='cpu-mock-', dir=probe.HERE) as name:
            request = Path(name) / 'request.json'
            request.write_text('{}')
            contract = dict(self.request, command=['MOCK', '--report', '{REPORT}'])
            process = SimpleNamespace(pid=12345, poll=lambda: None, wait=mock.Mock(return_value=-9))
            with mock.patch.object(probe, 'admit', return_value=contract), mock.patch.object(probe.subprocess, 'Popen', return_value=process) as spawn, mock.patch.object(probe.os, 'killpg') as kill, mock.patch.object(probe.time, 'monotonic', side_effect=[0, 0, 0, 31, 32]):
                with self.assertRaises(SystemExit):
                    probe.execute(request, 'mock')
                self.assertEqual(spawn.call_count, 1)
                kill.assert_called_once_with(12345, probe.signal.SIGKILL)
                process.wait.assert_called_once()
            result = json.loads((Path(name) / 'attempt/gpu-slot-release.json').read_text())
            self.assertTrue(result['gpu_slot_released'])
            self.assertEqual(result['live_owned_child_processes'], [])
            self.assertIn('timeout', result['error'])

    def test_previous_actual_probe_release_preserved(self):
        old = probe.ROOT / 'prepared-apple-v3/attempt'
        release = json.loads((old / 'gpu-slot-release.json').read_text())
        self.assertTrue(release['gpu_slot_released'])
        self.assertEqual(release['live_owned_child_processes'], [])
        self.assertEqual(probe.sha(old / 'apple-probe.json'), 'ed7524a125e239fa064395bf94d3974cb1cc28088367988ae395bd375b6dd488')


if __name__ == '__main__':
    unittest.main()
