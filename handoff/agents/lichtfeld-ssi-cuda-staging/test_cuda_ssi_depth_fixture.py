"""Offline preparation/evidence tests. No network/GPU/central build invocations.

python3 -B -m unittest -v test_cuda_ssi_depth_fixture.py
SSI_CUDA_CAPTURE=/.../evidence/<timestamp> enables actual-result provenance checks.
Parser-only synthetic buffers are never represented as actual CUDA results.
"""
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
sys.dont_write_bytecode=True
import cuda_ssi_depth_reference as o

class PreparationTests(unittest.TestCase):
    def test_frozen_ssi_delivery_untouched(self):
        old=json.loads((o.ROOT/'reviewed/frozen-ssi-delivery.json').read_text());root=Path(old['root'])
        self.assertEqual(o.sha((root/'validation/SHA256SUMS').read_bytes()),old['manifest_sha256'])
        for row in old['manifest'].splitlines():
            digest,name=row.split('  ',1);self.assertEqual(o.sha((root/name).read_bytes()),digest,name)

    def test_source_full_blobs_and_verbatim_excerpts(self):
        src=o.prepare_source();self.assertEqual(src['pinned_ref'],o.PIN)
        self.assertEqual(len(src['excerpts']),35);self.assertEqual(len(src['symbols']),9)
        self.assertEqual(sum(e['compiled'] for e in src['excerpts']),29)
        for e in src['excerpts']:
            text=(o.ROOT/'sources'/e['path']).read_text()
            self.assertEqual(o.sha(text.encode()),e['source_sha256'])
            self.assertEqual(o.sha(e['text'].encode()),e['excerpt_sha256'])
            self.assertIn(e['text'],''.join(text.splitlines(keepends=True)[e['start_line']-1:e['end_line']]))
            if e['compiled']:self.assertIn(e['text'],src['text'])
        self.assertNotIn('<<<',src['text']);self.assertNotIn('ransac_affine_fit(',src['text'])
        self.assertIn('sqrt(fmax(var_p, kMinVariance))',src['text'])
        self.assertIn('static_cast<double>(c.weighted_alpha)',src['text'])
        self.assertIn('grad_alpha[idx] = -g * c.e / c.alpha',src['text'])

    def test_scaffold_cache_only_and_worker_separation(self):
        worker,provenance=o.build_worker();compile(worker,'worker','exec')
        self.assertEqual(o.sha(worker.encode()),provenance['worker_sha256'])
        self.assertNotIn('urllib.request.urlopen',worker)
        self.assertNotIn('def reference(',worker);self.assertNotIn('frozen_objective',worker)
        self.assertIn('Verified cache required; downloads forbidden',worker)
        for name in ('nvrtcCompileProgram','nvrtcGetLoweredName','cuCtxSynchronize','cuCtxDestroy_v2','partial-observations.json'):
            self.assertIn(name,worker)
        self.assertIn('--use_fast_math',worker);self.assertIn('--gpu-architecture=sm_75',worker)
        compile(o.bootstrap_source(),'bootstrap','exec')
        self.assertNotIn('lichtfeld-parity-toolchain',o.bootstrap_source())
        self.assertIn('timeout=90',o.bootstrap_source())

    def test_cases_bits_schema_and_coverage(self):
        cases=o.fixture_inputs();self.assertEqual(len(cases),128)
        names={c['name'] for c in cases};self.assertEqual(len(names),len(cases))
        self.assertTrue({0,1}.issubset({c['model'] for c in cases}))
        self.assertTrue({0,1,31,32,33,255,256,257}.issubset({c['height']*c['width'] for c in cases}))
        for c in cases:
            n=c['height']*c['width'];self.assertLessEqual(n,4096)
            self.assertEqual(c['input_sha256'],o.sha(o.canonical({k:v for k,v in c.items() if k!='input_sha256'})))
            for k in ('depth_bits','alpha_bits','target_bits','pixel_weight_bits'):
                self.assertEqual(len(c[k]),n);self.assertTrue(all(0<=x<=0xffffffff for x in c[k]))
        for name in ('sum_alpha_overflow','expected_depth_overflow','m0_alpha_threshold','m1_negative_scale','deadband_m1_0',
                     'detached_depth_fd_-1','subnormal_weight','floor_nan','empty_0x0'):
            self.assertIn(name,names)

    def test_independent_objective_and_detached_finite_differences(self):
        for c in (c for c in o.fixture_inputs() if c['name'] in ('detachment_baseline','m0_w1_1x31','m1_w1_1x31')):
            ref=o.reference_values(c);finals=[o.bits(x) for x in ref['aligned_finals_bits']]
            for field,grad in (('depth_bits','grad_depth_bits'),('alpha_bits','grad_alpha_bits')):
                vec=[o.value(x) for x in c[field]]
                for i in (0,3,7):
                    old=vec[i];h=1e-6
                    vec[i]=old+h;plus=o.frozen_objective(c,finals,**{'depth' if field=='depth_bits' else 'alpha':vec})
                    vec[i]=old-h;minus=o.frozen_objective(c,finals,**{'depth' if field=='depth_bits' else 'alpha':vec});vec[i]=old
                    self.assertAlmostEqual((plus-minus)/(2*h),ref[grad][i],delta=3e-6+6e-5*abs(ref[grad][i]))

    def test_source_skip_disable_clamp_and_fit_gate(self):
        cs={c['name']:c for c in o.fixture_inputs()}
        for name in ('m0_absent_anchor','m1_invalid_anchor','m0_zero_roi','m1_floor_zero','m0_scale_nan'):
            r=o.reference_values(cs[name]);self.assertEqual(r['loss_bits'],[0]);self.assertTrue(all(x==0 for x in r['grad_depth_bits']))
        r=o.reference_values(cs['m0_fit_nonpositive']);self.assertEqual(r['aligned_finals_bits'][7],21);self.assertEqual(r['loss_bits'],[0])
        r=o.reference_values(cs['m0_raw_negative']);self.assertNotEqual(r['grad_depth_bits'][0],0);self.assertEqual(r['grad_alpha_bits'][0],0)
        self.assertEqual(o.band(.5,.5),0);self.assertEqual(o.band(-.5,.5),0)
        r=o.reference_values(cs['m0_q1000']);self.assertEqual(r['loss_bits'],[0])
        a=copy.deepcopy(cs['m0_q-1']);a['qstep_bits']=0
        self.assertEqual(o.reference_values(a),o.reference_values(cs['m0_q-1']))

    def test_no_remote_action_without_capture_authorization(self):
        before=set((o.ROOT/'attempts').glob('*'))
        with self.assertRaises(ValueError):o.capture(o.ROOT/'does-not-exist','0'*64,False)
        self.assertEqual(set((o.ROOT/'attempts').glob('*')),before)

    def test_cpp_loader_bounded_parser_only(self):
        # A zero-image authored metadata case encodes untouched canaries only.
        # This is parser input, NOT synthesized CUDA output/reference evidence.
        c=next(x for x in o.fixture_inputs() if x['name']=='empty_0x0')
        c.update(wrapper_refusal=1,primary_partial_words=[],primary_finals_bits=[o.CANARY]*10,
                 inverse_partial_words=[],aligned_finals_bits=[o.CANARY]*10,loss_partial_words=[],
                 grad_depth_bits=[],grad_alpha_bits=[],loss_bits=[o.CANARY])
        data=o.binary_fixture([c]);p=o.ROOT/'validation/parser-only-not-cuda.bin';p.write_bytes(data)
        source=o.ROOT/'validation/loader-test.cpp'
        source.write_text('''#include "mac_ssi_depth_cuda_fixture.hpp"
#include <iostream>
int main(int argc,char**argv){try{auto x=mac_ssi_depth_cuda_fixture::load(argv[1],std::stoull(argv[2]));
if(argc!=3 || x.size()!=1 || x[0].kernel_executed!=0)return 3;
std::cout<<"PASS parser-only canary transport; no CUDA evidence\\n";return 0;}catch(const std::exception& e){std::cerr<<e.what();return 2;}}
''')
        exe=o.ROOT/'validation/loader-test'
        cmd=['/opt/homebrew/opt/llvm/bin/clang++','-std=c++20','-Wall','-Wextra','-Werror','-I'+str(o.ROOT),str(source),'-o',str(exe)]
        subprocess.run(cmd,check=True,capture_output=True)
        good=subprocess.run([str(exe),str(p),str(o.fnv64(data))],capture_output=True,text=True);self.assertEqual(good.returncode,0,good.stderr)
        bad=subprocess.run([str(exe),str(p),'1'],capture_output=True);self.assertNotEqual(bad.returncode,0)
        truncated=o.ROOT/'validation/parser-only-truncated.bin';truncated.write_bytes(data[:-1])
        bad=subprocess.run([str(exe),str(truncated),str(o.fnv64(data[:-1]))],capture_output=True);self.assertNotEqual(bad.returncode,0)
        (o.ROOT/'validation/loader-test.log').write_text(good.stdout)

@unittest.skipUnless(os.environ.get('SSI_CUDA_ATTEMPT'),'blocked-attempt evidence not selected')
class BlockedAttemptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=Path(os.environ['SSI_CUDA_ATTEMPT'])
        cls.result=json.loads((cls.path/'raw-remote-result.json').read_text())
        cls.summary=json.loads((cls.path/'summary.json').read_text())

    def test_preflight_did_not_launch_worker_or_claim_cuda(self):
        self.assertEqual(self.result['status'],'blocked_idle_or_capacity_preflight_no_retry')
        self.assertFalse(self.result['preflight']['idle_enough'])
        self.assertGreater(self.result['preflight']['compute_process_count'],0)
        self.assertNotIn('build',self.result);self.assertNotIn('runs',self.result);self.assertNotIn('scratch',self.result)
        self.assertFalse(self.summary['cuda_executed']);self.assertFalse(self.summary['apple_executed'])
        self.assertFalse((self.path/'fixtures-run-1.bin').exists())
        self.assertFalse((self.path/'capture_binding.hpp').exists())

    def test_followup_identification_is_separate_readonly_evidence(self):
        root=o.ROOT/'diagnostics/20260921T005219652363Z'
        r=json.loads((root/'process-identification.json').read_text())
        self.assertTrue(r['follow_up_not_original_snapshot']);self.assertFalse(r['cuda_executed']);self.assertTrue(r['gpu_slot_released'])
        self.assertEqual(r['exit_code'],0)
        self.assertEqual(r['command'],['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'])
        self.assertEqual([x['pid'] for x in r['rows']],['1272','1280'])
        self.assertTrue(r['rows'][0]['process_name'].endswith('LogonUI.exe'));self.assertTrue(r['rows'][1]['process_name'].endswith('dwm.exe'))
        self.assertEqual(o.sha((root/'identification-query.py').read_bytes()),r['query_sha256'])
        for name,digest in json.loads((root/'manifest.json').read_text())['files'].items():
            self.assertEqual(o.sha((root/name).read_bytes()),digest)

    def test_prepared_request_and_policy_unchanged(self):
        request=(self.path/'request.json').read_bytes()
        self.assertEqual(o.sha(request),self.result['request_sha256'])
        self.assertEqual(json.loads(request)['numeric_policy'],o.POLICY)
        prepared=Path(self.result['prepared']);o.verify_prepared(prepared)
        self.assertEqual(request,(prepared/'request.json').read_bytes())
        self.assertEqual(o.sha((self.path/'controller-at-capture.py').read_bytes()),self.result['controller_sha256'])
        self.assertEqual(o.sha((self.path/'transport.py').read_bytes()),self.result['transport_sha256'])
        self.assertTrue((o.ROOT/'attempts'/(self.result['request_sha256']+'.json')).exists())

    def test_attempt_evidence_manifest(self):
        for name,digest in json.loads((self.path/'manifest.json').read_text())['files'].items():
            self.assertEqual(o.sha((self.path/name).read_bytes()),digest,name)

@unittest.skipUnless(os.environ.get('SSI_CUDA_CAPTURE'),'actual CUDA capture not yet selected; preparation tests are offline')
class ActualCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=Path(os.environ['SSI_CUDA_CAPTURE']);cls.result=json.loads((cls.path/'raw-remote-result.json').read_text())
        cls.req=json.loads((cls.path/'request.json').read_text());cls.summary=json.loads((cls.path/'summary.json').read_text())
        cls.runs=[json.loads((cls.path/f'run-{i}.json').read_text()) for i in (1,2)]

    def test_provenance_actual_compiler_driver_and_flags(self):
        r=self.result;self.assertEqual(r['stage'],'complete');self.assertEqual(r['reference_kind'],'extracted_pinned_cuda_kernels_nvrtc')
        self.assertEqual(r['host']['driver']['device_name'],'NVIDIA GeForce RTX 2080');self.assertEqual(r['host']['driver']['compute_capability'],[7,5])
        self.assertEqual(r['build']['nvrtc_version'],[12,8]);self.assertEqual(r['build']['options'][:3],['--std=c++20','--gpu-architecture=sm_75','--use_fast_math'])
        self.assertEqual(r['downloaded_bytes_this_run'],0);self.assertTrue(all(p['cache_used'] for p in r['packages']))
        self.assertTrue(r['preflight']['idle_enough']);self.assertEqual(r['preflight']['compute_process_count'],0)
        self.assertEqual(r['request_sha256'],o.sha((self.path/'request.json').read_bytes()))
        self.assertEqual(self.req['source'],o.prepare_source());self.assertEqual(self.req['numeric_policy'],o.POLICY)
        self.assertEqual(r['controller_sha256'],o.sha((self.path/'controller-at-capture.py').read_bytes()))
        for ext,rec in r['build']['artifacts'].items():self.assertEqual(o.sha((self.path/('compiled.'+ext)).read_bytes()),rec['sha256'])
        for rec in r['build']['dlls']:self.assertRegex(rec['sha256'],r'^[0-9a-f]{64}$')

    def test_raw_repeats_canaries_mutations_and_binary(self):
        self.assertEqual(self.runs[0],self.runs[1]);self.assertEqual(self.result['repeat_sha256'],[o.sha(o.canonical(x)) for x in self.runs])
        for run in self.runs:
            for c,inp in zip(run,self.req['inputs']):
                changed={'groups','kernel_executed','wrapper_refusal','stats_authority','finals_authority','gradient_authority','loss_authority','clamped_qstep_bits'}
                self.assertEqual({k:c[k] for k in inp if k not in changed},{k:v for k,v in inp.items() if k not in changed})
                self.assertEqual(inp['input_sha256'],o.sha(o.canonical({k:v for k,v in inp.items() if k!='input_sha256'})))
                if c['route']==1:self.assertEqual(c['aligned_finals_bits'],run[c['frozen_from_index']]['aligned_finals_bits'])
        for i,run in enumerate(self.runs,1):
            self.assertEqual((self.path/f'fixtures-run-{i}.bin').read_bytes(),o.binary_fixture(run))
            for c in run:
                audit=o.audit_case(c);self.assertTrue(audit['structural_passed'],(c['name'],audit['structural_errors']))
        self.assertLessEqual(self.result['peak_owned_device_payload_bytes'],160000)

    def test_observations_preserve_discrepancies_without_reclassifying(self):
        observed=json.loads((self.path/'numeric-observations.json').read_text())
        self.assertEqual(observed['policy'],o.POLICY)
        self.assertEqual(observed['runs'],[[o.audit_case(c) for c in run] for run in self.runs])
        detach=json.loads((self.path/'detachment-observations.json').read_text())
        self.assertEqual(detach,[o.detachment_audit(run) for run in self.runs])
        # Test observation integrity, NOT assert away actual numeric mismatches.
        self.assertFalse(self.summary['full_trainer_parity']);self.assertFalse(self.summary['apple_executed'])

    def test_artifact_manifest(self):
        for name,digest in json.loads((self.path/'manifest.json').read_text())['files'].items():
            self.assertEqual(o.sha((self.path/name).read_bytes()),digest,name)

if __name__=='__main__':unittest.main()
