#!/usr/bin/env python3
"""Offline input/source checks. Never imports or invokes the copied worker."""
import hashlib,json,sys,unittest
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;O=H/'offline-v2';R=H.parent
sys.path.insert(0,str(R/'source-ops-v2'))
from site_model import SiteOps,ROLES,sample
CAP=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Offline(unittest.TestCase):
    def test_exact_previously_executed_cuda_source(self):
        source=read(O/'source-provenance.json');old=read(CAP/'request.json')
        self.assertEqual(source,old['source']);self.assertEqual(sha(O/'extracted.cu'),source['sha256'])
        for x in source['excerpts']:
            if x['compiled']:self.assertIn(x['text'],source['text'])
        self.assertEqual(source['pinned_ref'],'02f40876803a2cfb78c9602be2dc05a4e433280f')
    def test_isolation_changes_only_normals_seeds_and_wrapper_metadata(self):
        r=read(O/'workload-design.json');inputs=r['inputs']
        for c in inputs:
            if c['route']!=1:continue
            base=inputs[c['frozen_from_index']];n=c['width']*c['height'];at=c['isolate_center']
            self.assertEqual(base['route'],0)
            for k in ('depth_bits','alpha_bits','roi_bits','fx_bits','fy_bits','cx_bits','cy_bits','weight_bits','weighted','height','width'):self.assertEqual(c[k],base[k])
            for j,v in enumerate(c['normal_bits']):self.assertEqual(v,base['normal_bits'][j]if j%n==at else 0)
            for field in ('normal','depth','alpha'):self.assertTrue(all(w==0 for w in c['seed_'+field+'_bits']))
    def test_selected_center_sample_is_unchanged(self):
        r=read(O/'workload-design.json');inputs=r['inputs']
        for c in inputs:
            if c['route']!=1:continue
            self.assertEqual(sample(c,c['isolate_center'],SiteOps(ROLES)),sample(inputs[c['frozen_from_index']],c['isolate_center'],SiteOps(ROLES)))
    def test_bounded_workload_and_frozen_control_order(self):
        r=read(O/'workload-design.json');self.assertEqual(r['cases'],85);self.assertEqual(r['planned_launches_per_repeat'],184)
        self.assertLessEqual(r['maximum_owned_device_bytes'],1048576);self.assertEqual(r['maximum_owned_device_bytes'],46932)
        for i,c in enumerate(r['inputs']):
            if c['route']==1:self.assertLess(c['frozen_from_index'],i)
        row=next(x for x in r['selection']if x['case']=='small_single_depth_65_64');self.assertIn(65,row['receivers'])
    def test_no_execution_authority_or_sealed_transport(self):
        r=read(O/'workload-design.json');self.assertFalse(r['cuda_executed']or r['remote_executed']or r['request_sealed']or r['transport_authored'])
        self.assertFalse(list(H.rglob('request.json')));self.assertFalse(list(H.rglob('gpu-slot-release.json')))
        compile((O/'reviewed-worker.py.txt').read_text(),'reviewed-worker','exec')
        for x in read(O/'cpu-predictions-NOT-CUDA.json'):self.assertTrue(x['cpu_model_only'])
    def test_manifest_and_original_primary_bounds(self):
        for name,h in read(O/'manifest.json')['files'].items():self.assertEqual(sha(O/name),h)
        r=read(O/'workload-design.json');self.assertEqual(r['numeric_policy']['primary_policy'],read(R/'full-foundation-v1/acceptance-policy.json'))
if __name__=='__main__':unittest.main(verbosity=2)
