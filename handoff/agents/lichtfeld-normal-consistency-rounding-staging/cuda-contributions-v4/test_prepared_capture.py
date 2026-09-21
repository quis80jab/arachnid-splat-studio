#!/usr/bin/env python3
"""CPU-only prepared-controller/admission/structural tests; no remote calls."""
import copy,json,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;P=H/'prepared-v4';SHA='6e732dd40f7de4d7db5a60b812e1641543d01cd669d67c31a58faf0a1b246871'
import capture_controller_v4 as c
import audit_capture_v2 as audit
CAP=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
class Prepared(unittest.TestCase):
    def test_complete_read_only_admission(self):
        with mock.patch.object(c.subprocess,'run')as remote:r,_=c.admit(P,SHA);remote.assert_not_called()
        self.assertEqual(len(r['inputs']),97);self.assertEqual(r['planned_launches_per_repeat'],208);self.assertFalse((P/'attempt').exists())
    def test_no_grant_no_remote_or_attempt(self):
        with mock.patch.object(c.subprocess,'run')as remote:
            with self.assertRaises(ValueError):c.capture(P,SHA,False)
            remote.assert_not_called()
        self.assertFalse((P/'attempt').exists())
    def test_bad_hash_refuses_offline(self):
        with mock.patch.object(c.subprocess,'run')as remote:
            with self.assertRaises(ValueError):c.admit(P,'0'*64)
            remote.assert_not_called()
    def test_unknown_process_refused_without_policy_relaxation(self):
        _,admission=c.admit(P,SHA)
        report=dict(gpu=dict(name='NVIDIA GeForce RTX 2080',utilization_percent=0,used_mib=21,total_mib=8192),elapsed_seconds=.1,process_rows=[dict(pid=1,reported_executable=r'C:\Windows\System32\unknown.exe')],identities=[dict(pid=1,error='unknown')])
        allowed,reasons=admission.decision(report);self.assertFalse(allowed);self.assertTrue(reasons)
        self.assertEqual(admission.POLICY['max_utilization_percent'],10);self.assertEqual(admission.POLICY['max_used_mib'],1024)
    def test_all_potential_geometric_contributors_included(self):
        r=c.read(P/'request.json');by={x['name']:x for x in r['inputs']}
        for row in r['selection']:
            base=by[row['case']];w=base['width'];n=w*base['height']
            expected={j for i in row['receivers']for j in (i-1,i+1,i-w,i+w)if 0<=j<n}
            self.assertTrue(expected.issubset(set(row['centers'])))
    def test_reviewed_source_and_worker_byte_identical(self):
        r=c.read(P/'request.json');old=c.read(CAP/'request.json')
        self.assertEqual(r['source'],old['source']);self.assertEqual(r['numeric_policy'],old['numeric_policy']);self.assertEqual(r['packages'],old['packages']);self.assertEqual(r['execution_admission'],old['execution_admission'])
        self.assertEqual((P/'authored-worker.py').read_bytes(),(CAP.parent.parent/'prepared/20260921T014135871838Z/authored-worker.py').read_bytes())
        self.assertEqual(r['expected_device_payload_bytes'],46932)
    def test_structural_checker_accepts_real_old_case_detects_guard(self):
        request=c.read(CAP/'request.json');observed=c.read(CAP/'run-1.json')[0]
        self.assertEqual(audit.check_case(observed,request['inputs'][0],request),[])
        changed=copy.deepcopy(observed);next(iter(changed['guards'].values()))['prefix'][0]^=1
        self.assertIn('guards',audit.check_case(changed,request['inputs'][0],request))
    def test_partial_real_observation_not_reported_as_no_cuda(self):
        # Reuse existing ACTUAL CUDA case solely to exercise the offline auditor.
        observed=c.read(CAP/'run-1.json')[0]
        with tempfile.TemporaryDirectory(dir=H,prefix='cpu-audit-test-')as tmp:
            out=Path(tmp);c.write(out/'raw-remote-result.json',dict(status='TEST_ONLY',supervisor_child_started=True,partial_observations=dict(current_cases=[observed])))
            summary=audit.audit(P,out);self.assertTrue(summary['actual_cuda_executed']);self.assertFalse(summary['structural_passed'])
    def test_uncertain_started_child_stays_unknown(self):
        with tempfile.TemporaryDirectory(dir=H,prefix='cpu-audit-test-')as tmp:
            out=Path(tmp);c.write(out/'raw-remote-result.json',dict(status='TEST_ONLY',supervisor_child_started=True))
            summary=audit.audit(P,out);self.assertIsNone(summary['actual_cuda_executed']);self.assertFalse(summary['structural_passed'])
if __name__=='__main__':unittest.main(verbosity=2)
