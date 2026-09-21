#!/usr/bin/env python3
"""Sealed request checks and CPU mocks. Never launches GPU-linked executables."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H))
import inline_probe as p
REQUEST=H/'prepared-v1/request.json'
SHA='4955fb51116375ad4b6dac658f12e947a602c083703e68db767137ed1fd3027f'
def read(x):return json.loads(x.read_text())
class Prepared(unittest.TestCase):
    def test_exact_readonly_admission(self):
        r=p.admit(REQUEST,SHA);self.assertEqual(r['baseline'],'8ba461b44c524b1d20c2b5029948a1e36da5d8d83b566b9d36aedd6552f54b61')
        self.assertFalse((REQUEST.parent/'attempt').exists());self.assertEqual(r['variants'],['inline_atomic'])
    def test_wrong_hash_refuses_without_attempt(self):
        with self.assertRaises(ValueError):p.admit(REQUEST,'0'*64)
        self.assertFalse((REQUEST.parent/'attempt').exists())
    def test_exact_commands_and_budgets(self):
        r=read(REQUEST);self.assertEqual(r['limits'],dict(attempts=1,variants=1,repeats_each=2,slot_seconds=60,device_seconds_total=30,session_budget_bytes=268435456,fixture_cases_each=119,pixels_per_case=1056,evaluate_calls_total_upper=234,compute_dispatches_total_upper=1170,report_bytes_each=16777216,log_bytes_total=262144))
        self.assertEqual(r['commands'],{'inline_atomic':p.command(REQUEST.parent,'inline_atomic')})
    def test_unchanged_policy_fixture_and_comparator(self):
        old=read(H.parent/'source-ops-v2/prepared-v2/request.json');r=read(REQUEST)
        self.assertEqual(r['policy'],old['policy'])
        for name in ('fixtures-run-1.bin','fixtures-run-2.bin'):
            key=str(p.CAPTURE/name);self.assertEqual(r['inputs'][key],old['inputs'][key])
        key=str(p.PARENT/'tests/mac_normal_consistency_cuda_test.cpp');self.assertEqual(r['inputs'][key],old['inputs'][key])
    def test_module_admission_before_after_records_exact_files(self):
        r=read(REQUEST);a=p.shader_snapshot(REQUEST,r,'inline_atomic')
        self.assertEqual(len(a),5);self.assertEqual(a,p.shader_snapshot(REQUEST,r,'inline_atomic'))
        self.assertTrue(all(r['inputs'][k]==v for k,v in a.items()))
    def test_private_accumulation_and_transactional_publication(self):
        s=(H/'candidate/normal_consistency.cpp').read_text()
        self.assertLess(s.index('copy(s,out.depth,depth);copy(s,out.alpha,alpha);'),s.index('launch("normal_consistency_gradient"'))
        self.assertIn('wr(active),wr(partials),rw(status),rw(depth),rw(alpha)',s)
        self.assertLess(s.index('s.read(status,1)'),s.index('copy(s,normal,out.normal)'))
        self.assertIn('if(std::bit_cast<uint32_t>(s.read(status,1)[0]))',s)
        self.assertIn('all caller outputs unchanged',s)
    def test_compiled_cas_location_and_immutable_previous_delivery(self):
        m=read(H/'validation-v1/manifest.json')
        self.assertEqual([x['cas_count']for x in m['shaders']],[0,0,2,0,0])
        old=read(H.parent/'source-ops-v2/result-delivery-manifest.json')
        for file,digest in old['files'].items():self.assertEqual(p.sha(file),digest,file)
    def test_numeric_failure_runs_exact_designed_repeat_cpu_mock(self):
        r=read(REQUEST);calls=[];children=[]
        class Child:
            def __init__(self,args,**kw):
                self.pid=987654;self.waited=0;calls.append(args);children.append(self)
                report=Path(args[args.index('--report')+1]);p.write(report,dict(schema='apple-cuda-normal-consistency-comparison-v1',tolerances=r['policy']['primary']['tolerances'],failures=17,checks=100))
            def poll(self):return 1
            def wait(self):self.waited+=1;return 1
        with tempfile.TemporaryDirectory(dir=H,prefix='cpu-mock-')as tmp:
            file=Path(tmp)/'request.json'
            with mock.patch.object(p,'admit',return_value=r),mock.patch.object(p,'shader_snapshot',return_value={'mock-only':'not-device-evidence'}),mock.patch.object(p.subprocess,'Popen',Child),mock.patch.object(p.os,'killpg')as kill:
                p.execute(file,'mock-only');kill.assert_not_called()
            release=read(Path(tmp)/'attempt/gpu-slot-release.json')
            self.assertEqual(len(calls),2);self.assertTrue(all(x.waited>=1 for x in children))
            self.assertEqual([x['failures']for x in release['runs']],[17,17]);self.assertTrue(release['completed']);self.assertEqual(release['live_owned_child_processes'],[])
    def test_timeout_reaps_owned_mock_and_does_not_repeat(self):
        r=read(REQUEST);children=[]
        class Child:
            def __init__(self,*a,**kw):self.pid=987654;self.waited=0;children.append(self)
            def poll(self):return None
            def wait(self):self.waited+=1;return -9
        with tempfile.TemporaryDirectory(dir=H,prefix='cpu-mock-')as tmp:
            file=Path(tmp)/'request.json'
            with mock.patch.object(p,'admit',return_value=r),mock.patch.object(p,'shader_snapshot',return_value={}),mock.patch.object(p.subprocess,'Popen',Child),mock.patch.object(p.os,'killpg')as kill,mock.patch.object(p.time,'monotonic',side_effect=[0,0,0,31,31]):
                with self.assertRaises(SystemExit):p.execute(file,'mock-only')
                kill.assert_called_once_with(987654,p.signal.SIGKILL)
            release=read(Path(tmp)/'attempt/gpu-slot-release.json')
            self.assertEqual(len(children),1);self.assertEqual(children[0].waited,1);self.assertTrue(release['gpu_slot_released']);self.assertTrue(release['no_retry'])
if __name__=='__main__':unittest.main(verbosity=2)
