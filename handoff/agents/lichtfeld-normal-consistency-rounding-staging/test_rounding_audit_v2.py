"""Offline evidence/admission regression tests. Never construct a device."""
import hashlib,json,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.dont_write_bytecode=True
import audit_rounding_v2 as audit
import apple_probe_v2 as probe
ROOT=Path(__file__).resolve().parent
AUDIT=ROOT/'audit-20260921-v3'
REQUEST=ROOT/'prepared-apple-v3/request.json'
class Audit(unittest.TestCase):
    def test_original_evidence_and_current_source_bytes(self):
        p=audit.verify_inputs();self.assertEqual(p['actual_cuda_manifest_entries'],22)
        self.assertTrue(all(r['matches_old_baseline'] for r in p['current_baseline']))
    def test_audit_files_immutable(self):
        for name,digest in json.loads((AUDIT/'manifest.json').read_text())['files'].items():self.assertEqual(audit.sha(AUDIT/name),digest)
    def test_both_repeats_and_two_application_coverage(self):
        report=json.loads((AUDIT/'candidate-audit.json').read_text())
        for name,m in report['models'].items():
            s=m['summary'];self.assertEqual((s['cases'],s['applications'],s['components']),(102,104,160158))
            differences=[d for c in m['cases'] for d in c['differences']]
            self.assertEqual(s['outside_policy'],sum(not d['within_policy'] for d in differences))
            self.assertEqual(s['raw_differences'],sum(d['model_bits']!=d['cuda_bits'] for d in differences))
            self.assertEqual({d['repeat'] for d in differences},{1,2})
            self.assertEqual({d['application'] for d in differences},{1,2})
            self.assertTrue(m['cpu_hypothesis_only'])
        self.assertEqual(report['models']['candidate_tangent_fma_rn']['summary']['outside_policy'],1668)
        self.assertEqual(report['models']['candidate_tangent_fma_rn']['summary']['unexplained_by_any_serial_order'],526)
    def test_disjoint_witness_uses_same_input_and_exact_zero_sum(self):
        r=json.loads((AUDIT/'independent-intervals.json').read_text());w=r['exact_witness']
        self.assertEqual(w['mathematical_increment_exact_rational'],'0');self.assertEqual(w['seed_bits'],0xbca3d70a)
        for x in w['witnesses']:
            self.assertEqual(x['cuda_bits'],0xbca4211d);self.assertEqual(x['independent_value'],audit.value(w['seed_bits']))
            self.assertGreater(x['gap'],3e-5);self.assertEqual(x['cuda_policy'],[5e-7,1e-4]);self.assertEqual(x['independent_policy'],[5e-7,1e-4])
        second=[x for x in r['disjoint_intervals'] if x['application']==2 and x['field']=='depth'];self.assertTrue(second)
        self.assertTrue(all(x['independent_policy']==[1e-6,2e-4] and x['cuda_policy']==[5e-7,1e-4] for x in second))
    def test_stored_repeat_nondeterminism_not_rewritten(self):
        r=json.loads((AUDIT/'repeat-differences.json').read_text());self.assertEqual(len(r['differences']),270)
        self.assertEqual(r['disjoint_cuda_repeat_intervals'],[])
    def test_prepared_hash_admission_is_offline(self):
        with patch.object(probe.subprocess,'Popen',side_effect=AssertionError('No child allowed')):
            r=probe.admit(REQUEST,probe.sha(REQUEST));self.assertEqual(r['limits']['dispatches'],12);self.assertFalse(r['gpu_executed'])
            self.assertEqual(r['cases'],['small_depth_exact_seeded','cross_boundary_near','ordinary_w0_11x12'])
            self.assertTrue(r['parent_owns_runtime_admission']);self.assertFalse((REQUEST.parent/'attempt').exists())
    def test_request_and_payload_drift_refuse_before_device(self):
        with patch.object(probe.subprocess,'Popen',side_effect=AssertionError('No child allowed')):
            with self.assertRaisesRegex(ValueError,'Request hash mismatch'):probe.admit(REQUEST,'0'*64)
            original=probe.sha
            def drift(p):return '0'*64 if Path(p)==ROOT/'normal_depth_tangent.slangh' else original(p)
            with patch.object(probe,'sha',side_effect=drift):
                with self.assertRaisesRegex(ValueError,'Admission hash drift'):probe.admit(REQUEST,original(REQUEST))
    def test_probe_scope_and_output_bound(self):
        r=json.loads(REQUEST.read_text());self.assertEqual(r['limits'],probe.LIMITS)
        cpp=(ROOT/'mac_normal_consistency_rounding_probe_v2.cpp').read_text();self.assertIn('args.at("--renderer-shader-dir")',cpp)
        self.assertNotIn('find_shaders({})',cpp);self.assertIn('repeat<=2',cpp);self.assertIn('32u*1024*1024',cpp)
        self.assertEqual(r['command'].count('--execute-gpu'),1);self.assertTrue(Path(r['command'][0]).is_relative_to(ROOT))
if __name__=='__main__':unittest.main(verbosity=2)
