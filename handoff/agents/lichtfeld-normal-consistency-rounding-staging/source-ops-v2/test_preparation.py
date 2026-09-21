"""Offline qualification of the NEW prepared request; no GPU execution."""
import json
from pathlib import Path
import unittest
from unittest import mock
import operation_probe_v2 as probe

REQUEST_SHA='853b3fc9c880044378d96f7d5ab8c1a5c8647c420eff6e51407220d282d30836'
PREP=probe.HERE/'prepared-v2'

class PreparationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request=probe.admit(PREP/'request.json',REQUEST_SHA)

    def test_original_full_actual_evidence_preserved(self):
        result=probe.ROOT/'full-foundation-v1'
        for name,digest in json.loads((result/'result-manifest.json').read_text())['files'].items():
            self.assertEqual(probe.sha(result/name),digest)
        summary=json.loads((result/'results-v1/summary.json').read_text())
        self.assertEqual(summary['candidate_failures_each'],1668)
        self.assertEqual(summary['transitions_per_apple_repeat']['newly_failed'],82)
        self.assertFalse(summary['primary_cuda_qualified'])

    def test_unmodified_comparator_and_cuda_policy(self):
        self.assertEqual(probe.sha(PREP/'parent-comparator'),probe.sha(probe.BUILD/'lichtfeld_mac_normal_consistency_cuda_test'))
        policy=json.loads((probe.ROOT/'full-foundation-v1/acceptance-policy.json').read_text())
        self.assertEqual(self.request['policy'],policy)
        self.assertEqual(self.request['baseline'],probe.BASELINE)
        self.assertTrue(policy['independent_diagnostic']['original_bounds_and_results_preserved'])

    def test_division_control_reproduces_current_apple_before_change(self):
        audit=json.loads((probe.HERE/'site-audit-v1/summary.json').read_text())
        rows={r['name']:r['counts']for r in audit['configs']}
        self.assertEqual(rows['actual_apple_model']['actual_apple_words_compared'],80079)
        self.assertEqual(rows['actual_apple_model']['different_from_actual_apple'],0)
        self.assertEqual(rows['actual_apple_model']['failed'],1668)
        self.assertEqual(rows['depth_adjoint_scale']['failed'],1224)
        self.assertEqual(rows['ray']['failed'],1496)
        self.assertEqual(rows['all_division_sites']['failed'],1048)
        self.assertEqual(rows['dot_fma_only']['failed'],1668)

    def test_atomic_cpp_private_seed_copies_and_rw_declarations(self):
        source=(probe.HERE/'atomic-candidate-v2/normal_consistency.cpp').read_text()
        self.assertLess(source.index('copy(s,out.depth,depth);copy(s,out.alpha,alpha);'),source.index('launch("normal_consistency_stats"'))
        self.assertIn('rd(out.depth),rd(out.alpha),rw(depth),rw(alpha),rw(status)',source)
        self.assertLess(source.index('s.read(status,1)'),source.index('copy(s,normal,out.normal)'))
        review=json.loads((probe.HERE/'preparation-review-v1.json').read_text())
        self.assertEqual(review['status'],'WITHDRAWN BEFORE GPU EXECUTION')
        self.assertFalse(review['gpu_executed'])
        self.assertFalse((probe.HERE/'prepared/attempt').exists())

    def test_atomic_change_confined_to_accumulation_shader(self):
        validation=json.loads((probe.HERE/'atomic-validation-v1/manifest.json').read_text())
        self.assertEqual(validation['syntax_exit'],0)
        for record in validation['shaders']:
            stage=record['stage'];name='normal_consistency_'+stage+'.spv'
            self.assertEqual(record['compare_exchange'],2 if stage=='gather' else 0)
            self.assertEqual(record['atomic_read'],2 if stage=='gather' else 0)
            self.assertTrue(record['validated'])
            if stage!='gather':self.assertEqual(probe.sha(PREP/'division_gather'/name),probe.sha(PREP/'division_atomic'/name))
        for name in ('normal_consistency.slang','normal_depth_tangent.slangh','normal_loss_soft64.slangh'):
            self.assertEqual(probe.sha(probe.HERE/'atomic-candidate'/name),probe.sha(probe.HERE/'atomic-candidate-v2'/name))

    def test_serial_order_enumeration_not_promoted_to_schedule(self):
        result=json.loads((probe.HERE/'accumulation-audit-v1/summary.json').read_text())
        self.assertEqual(result['native_residual_receivers'],524)
        self.assertEqual(result['multi_warp_residual_receivers'],524)
        self.assertEqual(result['enumeration']['no_order_fits_both_fixed_repeats'],0)
        self.assertFalse(result['production_gather_changed'])
        self.assertIn('not cuda scheduling', (probe.HERE/'atomic-candidate-v2/normal_consistency.slang').read_text().lower())

    def test_cpu_mechanism_checks_are_not_device_evidence(self):
        result=json.loads((probe.HERE/'cpu-validation-v1/manifest.json').read_text())
        self.assertFalse(result['gpu_executed'])
        for run in result['records']:
            self.assertEqual(run['cpu_run_exit'],0)
            self.assertIn('22 checks',run['output'])
        self.assertEqual(len(result['records']),2)

    def test_bounded_unexecuted_request_and_wrong_hash_refusal(self):
        self.assertEqual(self.request['limits']['compute_dispatches_total_upper'],2340)
        self.assertEqual(self.request['limits']['device_seconds_total'],30)
        self.assertEqual(self.request['variants'],['division_gather','division_atomic'])
        self.assertFalse(self.request['gpu_executed'])
        self.assertFalse((PREP/'attempt').exists())
        with mock.patch.object(probe.subprocess,'Popen')as spawn:
            with self.assertRaisesRegex(ValueError,'SHA256'):probe.admit(PREP/'request.json','0'*64)
            spawn.assert_not_called()

if __name__=='__main__':unittest.main()
