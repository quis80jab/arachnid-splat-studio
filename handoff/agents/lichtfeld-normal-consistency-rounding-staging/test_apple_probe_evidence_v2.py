"""Post-capture provenance/analysis checks. No GPU execution or tolerance changes."""
import json,unittest,sys
from pathlib import Path
sys.dont_write_bytecode=True
import analyze_apple_probe_v2 as analysis
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'apple-analysis-20260921-v2'
class Evidence(unittest.TestCase):
 def test_raw_authority_and_release(self):
  self.assertEqual(analysis.sha(analysis.REQUEST),analysis.REQUEST_SHA);self.assertEqual(analysis.sha(analysis.REPORT),analysis.REPORT_SHA)
  r=json.loads((analysis.REQUEST.parent/'attempt/gpu-slot-release.json').read_text());self.assertTrue(r['completed']);self.assertEqual(r['exit_code'],0);self.assertTrue(r['gpu_slot_released']);self.assertEqual(r['live_owned_child_processes'],[])
 def test_analysis_manifest_and_raw_bounds(self):
  m=json.loads((OUT/'manifest.json').read_text())
  for name,digest in m['inputs'].items():self.assertEqual(analysis.sha(Path(name)),digest)
  for name,digest in m['files'].items():self.assertEqual(analysis.sha(OUT/name),digest)
  self.assertLessEqual(analysis.REPORT.stat().st_size,4194304)
  self.assertLessEqual((analysis.REPORT.parent/'device.log').stat().st_size,262144)
 def test_records_are_complete_and_repeat_equality_is_observed(self):
  report=json.loads(analysis.REPORT.read_text());self.assertEqual(report['device'],'Apple M1 Pro');self.assertEqual(len(report['records']),12)
  pairs={}
  for r in report['records']:
   self.assertEqual(r['status'],0);self.assertEqual(len(r['words']),132*64);pairs.setdefault((r['name'],r['shader']),[]).append(r)
   for p in range(132):self.assertEqual(r['words'][64*p+53:64*p+64],[0]*11)
  self.assertEqual(len(pairs),6)
  for pair in pairs.values():self.assertEqual(pair[0]['words'],pair[1]['words'])
 def test_actual_trace_matches_offline_fusion_prediction(self):
  s=json.loads((OUT/'summary.json').read_text());self.assertEqual(s['cpu_active_trace_words_compared'],50032);self.assertEqual(s['cpu_active_trace_raw_differences'],0);self.assertEqual(s['cpu_membership_differences'],0)
  self.assertEqual(s['isolated_actual_cuda_comparison'],{'baseline':{'compared':96,'exact':32},'candidate':{'compared':96,'exact':96}})
  self.assertEqual(s['variant_raw_differences'],9248)
 def test_candidate_remaining_failures_are_explicit(self):
  s=json.loads((OUT/'summary.json').read_text());tiny=next(c for c in s['cases']if c['name']=='small_depth_exact_seeded');self.assertEqual(tiny['candidate_reconstruction_summary']['outside_cuda_policy'],92)
  self.assertEqual(sum(not d['within_policy']for d in tiny['candidate_reconstruction_differences']),92)
  self.assertFalse(s['policy_changed']);self.assertTrue(s['disjoint_policy_resolution'].startswith('OPEN'))
 def test_receiver14_fix_does_not_resolve_math_interval_conflict(self):
  records=json.loads((OUT/'cpu-reconstructed-outputs.json').read_text())
  for r in records:
   if r['name']!='small_depth_exact_seeded':continue
   w=r['receiver14'];self.assertIn('CPU reconstruction',r['authority'])
   if r['shader']=='candidate':
    self.assertEqual(w['cpu_reconstructed_bits'],0xbca4211d);self.assertEqual(w['cuda_bits'],[0xbca4211d]*2)
   else:self.assertEqual(w['cpu_reconstructed_bits'],0xbca48000)
  conflict=json.loads((ROOT/'audit-20260921-v3/independent-intervals.json').read_text())['exact_witness']
  self.assertTrue(all(w['gap']>3e-5 for w in conflict['witnesses']))
 def test_old_candidate_delivery_not_modified(self):
  handoff=json.loads((ROOT/'HANDOFF.json').read_text())
  for f in handoff['files']:self.assertEqual(analysis.sha(Path(f['path'])),f['sha256'])
if __name__=='__main__':unittest.main(verbosity=2)
