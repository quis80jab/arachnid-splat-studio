#!/usr/bin/env python3
"""Post-run offline evidence tests; no execution, retries, or tolerance edits."""
import hashlib,json,struct,unittest
from pathlib import Path
H=Path(__file__).resolve().parent;P=H/'prepared-v1';A=P/'attempt';O=H/'results-v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def val(w):return struct.unpack('<f',struct.pack('<I',w))[0]
class Result(unittest.TestCase):
    def test_complete_release_and_original_request(self):
        x=read(A/'gpu-slot-release.json');self.assertTrue(x['completed']and x['gpu_slot_released']and x['no_retry']);self.assertEqual(x['live_owned_child_processes'],[])
        self.assertEqual(len(x['runs']),2);self.assertEqual(x['request_sha256'],sha(P/'request.json'));self.assertLess(x['elapsed_seconds'],30)
    def test_preserved_preparation_and_previous_failed_delivery(self):
        for m in (H/'prepared-delivery-manifest.json',H.parent/'source-ops-v2/result-delivery-manifest.json'):
            for path,h in read(m)['files'].items():self.assertEqual(sha(Path(path)),h,path)
    def test_result_hashes_and_exact_repeat_observation(self):
        s=read(O/'summary.json');self.assertFalse(s['primary_cuda_qualified']);self.assertEqual(s['raw_repeat_differences'],0)
        for row in s['repeats']:
            self.assertEqual(row['failures'],1048);self.assertEqual(row['checks'],162022);self.assertEqual(row['raw_differences'],4725)
            self.assertEqual(sha(A/f"inline_atomic-repeat-{row['repeat']}.json"),row['report_sha256']);self.assertTrue(row['equal_previous_report_bytes'])
        for name,h in read(O/'manifest.json')['files'].items():self.assertEqual(sha(O/name),h)
    def test_first_words_and_unchanged_bounds(self):
        rows=read(O/'failed-components.json');self.assertEqual(len(rows),2096);policy=read(P/'request.json')['policy']['primary']['tolerances']
        for r in rows:
            a,b=val(r['apple_bits']),val(r['cuda_bits']);at,rt=policy[r['field']]
            self.assertEqual(r['original_bound'],at+rt*abs(b));self.assertGreater(abs(a-b),r['original_bound'])
        first=read(O/'first-failing-words.json')[0];self.assertEqual((first['index'],first['apple_hex'],first['cuda_hex']),(20,'0xbca3a11d','0xbca38000'))
    def test_module_paths_hashes_before_after(self):
        r=read(P/'request.json')
        for i in (1,2):
            a=read(A/f'shader-admission-inline_atomic-{i}-before.json');b=read(A/f'shader-admission-inline_atomic-{i}-after.json')
            self.assertEqual(a,b);self.assertEqual(len(a),5)
            for p,h in a.items():self.assertEqual(r['inputs'][p],h);self.assertEqual(sha(Path(p)),h)
    def test_failure_topology_and_no_reclassification(self):
        s=read(O/'summary.json');self.assertEqual(s['failed_cases'],32);self.assertEqual(s['failed_fields'],{'depth':1048});self.assertEqual(s['ordinary_failures'],0)
        for row in s['repeats']:self.assertEqual((row['refusals'],row['api_gaps'],row['applications']),(13,4,104))
if __name__=='__main__':unittest.main(verbosity=2)
