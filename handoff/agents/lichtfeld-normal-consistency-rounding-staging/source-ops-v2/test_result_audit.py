#!/usr/bin/env python3
"""Offline evidence regression checks only. Never launches an executable."""
import hashlib,json,math,struct,unittest
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
CAP=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def value(b):return struct.unpack('<f',struct.pack('<I',b))[0]
class Results(unittest.TestCase):
    def test_immutable_admitted_staging_and_cuda(self):
        r=read(H/'prepared-v2/request.json')
        self.assertEqual(sha(H/'prepared-v2/request.json'),'853b3fc9c880044378d96f7d5ab8c1a5c8647c420eff6e51407220d282d30836')
        for name,digest in r['inputs'].items():
            if Path(name).is_relative_to(R):self.assertEqual(sha(Path(name)),digest,name)
        for name,digest in read(CAP/'manifest.json')['files'].items():self.assertEqual(sha(CAP/name),digest,name)
    def test_release_reaped_and_declared_matrix(self):
        r=read(H/'prepared-v2/attempt/gpu-slot-release.json')
        self.assertTrue(r['completed']and r['gpu_slot_released']and r['no_retry'])
        self.assertEqual(r['live_owned_child_processes'],[]);self.assertLess(r['elapsed_seconds'],30)
        self.assertEqual([(a['variant'],a['repeat'])for a in r['runs']],[(v,i)for v in ('division_gather','division_atomic')for i in (1,2)])
        for a in r['runs']:
            p=H/f"prepared-v2/attempt/{a['variant']}-repeat-{a['repeat']}.json"
            self.assertEqual(sha(p),a['report_sha256']);self.assertEqual(a['exit_code'],1)
    def test_all_failed_components_keep_original_predicate(self):
        report=read(H/'prepared-v2/attempt/division_gather-repeat-1.json')
        policy=read(R/'full-foundation-v1/acceptance-policy.json')['primary']['tolerances']
        self.assertEqual(report['tolerances'],policy)
        rows=read(H/'results-v1/failed-components.json');self.assertEqual(len(rows),4*1048)
        for row in rows:
            a,b=value(row['apple_bits']),value(row['cuda_bits']);at,rt=policy[row['field']]
            self.assertEqual(row['bound'],at+rt*abs(b));self.assertGreater(abs(a-b),row['bound'])
        self.assertFalse(read(H/'results-v1/summary.json')['primary_cuda_qualified'])
    def test_repeat_identity_is_observed_not_scheduler_claim(self):
        r=read(H/'results-v1/summary.json')
        self.assertEqual(r['raw_output_repeat_or_variant_differences'],0)
        self.assertEqual(r['failed_cases'],32);self.assertEqual(r['failed_fields'],{'depth':1048})
        self.assertEqual(r['transitions']['tangent_fma'],dict(previous=1668,resolved=620,persistent=1048,new=0))
        self.assertEqual(r['transitions']['original']['new'],36)
        self.assertTrue(all(x['model_word_mismatches']==0 and x['model_words']==80079 for x in r['results']))
    def test_link_and_spirv_variants_are_distinct(self):
        a=read(H/'dispatch-audit-v2/summary.json');b=read(H/'link-calls-v2/summary.json')
        self.assertFalse(a['dispatch_or_link_substitution_found'])
        self.assertEqual(a['binary_foundation']['division_atomic']['evaluate']['plan_transfer_calls'],7)
        self.assertEqual(a['binary_foundation']['division_gather']['evaluate']['plan_transfer_calls'],5)
        self.assertEqual(a['shaders']['division_atomic-normal_consistency_gather']['cas'],2)
        self.assertEqual(a['shaders']['division_gather-normal_consistency_gather']['cas'],0)
        self.assertTrue(all(not row['foundation_dynamic_binding']for row in b['binaries']))
    def test_packaged_audit_file_hashes(self):
        for child in ('results-v1','dispatch-audit-v2','link-calls-v2'):
            for name,digest in read(H/child/'manifest.json')['files'].items():self.assertEqual(sha(H/child/name),digest,name)
    def test_order_findings_preserve_arithmetic_limitations(self):
        o=read(R/'source-order-v3/evidence-v1/summary.json')
        self.assertEqual(o['counts']['failed_without_exact_order'],0)
        self.assertEqual(o['counts']['failed_comparisons'],1048)
        self.assertEqual(o['counts']['no_exact_word_under_any_order'],1679)
        self.assertEqual((o['isolated_cuda_term_checks'],o['isolated_cuda_term_exact']),(48,48))
        self.assertTrue(o['no_scheduler_correction_established'])
    def test_compact_word_evidence_matches_actual_report(self):
        rows=read(R/'source-order-v3/compact-v1/residual-components.json')
        actual={c['name']:c for c in read(H/'prepared-v2/attempt/division_atomic-repeat-1.json')['cases']}
        self.assertEqual(len(rows),1048)
        for r in rows:
            self.assertEqual(r['apple_bits'],actual[r['case']]['outputs'][r['application']-1][r['field']+'Bits'][r['index']])
            self.assertIn(r['cuda_bits'],r['possible_words'])
class InlineCandidate(unittest.TestCase):
    def test_no_sealed_or_executed_next_request(self):
        h=R/'inline-atomic-v3';self.assertFalse(list(h.rglob('request.json')))
        s=read(h/'source-manifest.json');self.assertFalse(s['gpu_executed']);self.assertFalse(s['request_sealed'])
    def test_atomic_helpers_unchanged(self):
        old=(H/'atomic-candidate-v2/normal_consistency.slang').read_text()
        new=(R/'inline-atomic-v3/candidate/normal_consistency.slang').read_text()
        def helpers(s):return s[s.index('void source_atomic_depth_add'):s.index('[shader',s.index('void source_atomic_depth_add'))]
        self.assertEqual(helpers(old),helpers(new))
        # Numeric primitives between bad() and sample implementation are identical.
        self.assertEqual(old[old.index('void bad()'):old.index('Sample sample')],new[new.index('void bad()'):new.index('Sample sample')])
    def test_new_gradient_bindings_private_seed_barriers(self):
        old=(H/'atomic-candidate-v2/normal_consistency.cpp').read_text();new=(R/'inline-atomic-v3/candidate/normal_consistency.cpp').read_text()
        restored=new.replace('{"normal_consistency_gradient",13}','{"normal_consistency_gradient",11}').replace('wr(active),wr(partials),rw(status),rw(depth),rw(alpha)','wr(active),wr(partials),rw(status)')
        self.assertEqual(restored,old)
    def test_validated_cas_only_in_gradient(self):
        h=R/'inline-atomic-v3';m=read(h/'validation-v1/manifest.json')
        self.assertEqual(m['syntax_exit'],0);self.assertFalse(m['gpu_executed'])
        self.assertFalse(m['binary_linked']);self.assertEqual(len(m['shaders']),5)
        for row in m['shaders']:
            self.assertEqual(row['cas_count'],2 if row['stage']=='gradient'else 0)
            self.assertEqual(sha(h/'validation-v1'/('normal_consistency_'+row['stage']+'.spv')),row['sha256'])
if __name__=='__main__':unittest.main(verbosity=2)
