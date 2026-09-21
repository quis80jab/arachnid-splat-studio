"""Offline-only preparation/provenance tests. No GPU or network calls.

NORMAL_CONSISTENCY_CUDA_CAPTURE=/.../evidence/<timestamp> enables actual-evidence
checks. Parser-only files are explicitly synthetic and never CUDA evidence.
"""
import ast
import copy
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
sys.dont_write_bytecode = True
from normal_consistency_common import *
from normal_consistency_cases import fixture_inputs
from normal_consistency_cpu import reference, possible_orders
from normal_consistency_source import prepare_source
from normal_consistency_audit import audit_case, binary_fixture, cancellation_report, repeat_differences
import cuda_normal_consistency_reference as controller
import windows_ui_admission as admission


class PreparationTests(unittest.TestCase):
    def test_source_pin_blobs_exact_excerpts_and_host_authority(self):
        source=prepare_source();self.assertEqual(len(source['excerpts']),33)
        self.assertEqual(sum(e['compiled'] for e in source['excerpts']),29)
        self.assertEqual(len(source['symbols']),6)
        self.assertEqual(source['pinned_ref'],PIN)
        for e in source['excerpts']:
            raw=(ROOT/'sources'/e['path']).read_text()
            self.assertEqual(sha(raw.encode()),e['source_sha256'])
            self.assertEqual(sha(e['text'].encode()),e['excerpt_sha256'])
            self.assertIn(e['text'],''.join(raw.splitlines(keepends=True)[e['start_line']-1:e['end_line']]))
            if e['compiled']:self.assertIn(e['text'],source['text'])
        self.assertNotIn('<<<',source['text'])
        self.assertNotIn('prior_depth_grad_kernel',source['text'])
        self.assertIn('atomicAdd(&grad_depth_accum[neighbor_idx[i]], g_e[i] * inv_a);',source['text'])
        self.assertIn('count >= kNormalConsistencyMinValidCount',source['text'])
        self.assertEqual(sha((ROOT/'sources/src/training/kernels/normal_consistency_loss.cu').read_bytes()),
                         '77ed2f5c5b9e456688d69848a806842cf257df5973a57e28f234eb71bcd16ee1')

    def test_cached_worker_and_bounded_supervisor(self):
        worker,scaffold=controller.build_worker();compile(worker,'worker.py','exec')
        self.assertEqual(sha(worker.encode()),scaffold['worker_sha256'])
        self.assertIn('Verified cache required; downloads forbidden',worker)
        self.assertNotIn('urllib.request.urlopen',worker)
        self.assertNotIn('def reference(',worker)
        for token in ('nvrtcGetLoweredName','cuCtxDestroy_v2','cuCtxSynchronize','partial-observations.json','C.Structure'):
            self.assertIn(token,worker)
        bootstrap=controller.bootstrap_source();compile(bootstrap,'bootstrap.py','exec')
        self.assertIn('timeout=90',bootstrap);self.assertNotIn('lichtfeld-parity-toolchain',bootstrap)
        self.assertEqual((ROOT/'windows_ui_admission.py').read_bytes(),(ROOT/'reviewed/windows_ui_admission_original.py').read_bytes())

    def test_input_identity_and_exact_coordinator_case(self):
        cases=fixture_inputs();self.assertEqual(len(cases),119)
        self.assertEqual(len({c['name'] for c in cases}),len(cases))
        for c in cases:
            self.assertEqual(c['input_sha256'],sha(canonical({k:v for k,v in c.items() if k!='input_sha256'})))
            n=c['height']*c['width'];self.assertLessEqual(n,4096)
            self.assertLessEqual(4*(11*n+6+6*c['groups']+TAIL+9*8),1048576)
            for key in ('normal_bits','depth_bits','alpha_bits','roi_bits','seed_normal_bits','seed_depth_bits','seed_alpha_bits'):
                self.assertEqual(len(c[key]),3*n if 'normal' in key else n)
        c=cases[0];self.assertEqual((c['height'],c['width'],c['weighted']),(11,12,0))
        self.assertEqual(c['depth_bits'],[bits(.5e-6)]*132);self.assertEqual(c['alpha_bits'],[bits(.5)]*132)
        self.assertEqual(c['normal_bits'],[bits(1)]*132+[0]*264)
        self.assertEqual([c[k] for k in ('fx_bits','fy_bits','cx_bits','cy_bits','weight_bits')],list(map(bits,(1,1,0,0,.05))))
        for key,x in [('seed_normal_bits',.01),('seed_depth_bits',-.02),('seed_alpha_bits',.03)]:
            self.assertEqual(c[key][0],0x80000000);self.assertEqual(c[key][1:],[bits(x)]*(len(c[key])-1))

    def test_independent_fp32_matches_eight_parent_cpu_rows(self):
        parent=json.loads((ROOT/'reviewed/parent-tiny-float32-diagnostic.json').read_text())
        self.assertFalse(parent['gpuExecuted']);self.assertFalse(parent['tolerancesChanged'])
        c=fixture_inputs()[0];r=reference(c,'fp32_gather');d=reference(c,'double');exact=reference(c,'decimal')
        for row in parent['rows']:
            i=row['pixel'];self.assertEqual(bits(r['outputs']['grad_depth_bits'][i]),row['float32Bits'])
            self.assertEqual([float(v) for _,v in r['depth_terms'][i]],row['neighborContributions'])
            self.assertAlmostEqual(d['outputs']['grad_depth_bits'][i],value(c['seed_depth_bits'][i]),delta=1e-11)
            self.assertAlmostEqual(exact['outputs']['grad_depth_bits'][i],value(c['seed_depth_bits'][i]),delta=1e-15)
        self.assertNotEqual(bits(r['outputs']['grad_depth_bits'][14]),bits(d['outputs']['grad_depth_bits'][14]))

    def test_validity_threshold_before_float_diagnostic_rounding(self):
        cs={c['name']:c for c in fixture_inputs()}
        r=reference(cs['inclusive_count64_weight16'])
        self.assertEqual(r['finals'][:3],[1,16,64])
        self.assertAlmostEqual(r['outputs']['loss_bits'][0],value(cs['inclusive_count64_weight16']['weight_bits']),delta=1e-15)
        r=reference(cs['weight_just_below16_rounds16']);self.assertEqual(r['finals'][0],0)
        self.assertLess(r['finals'][1],16);self.assertEqual(f32(r['finals'][1]),16)
        self.assertEqual(reference(cs['count63'])['finals'][0],0)
        self.assertEqual(reference(cs['count65'])['finals'][2],65)

    def test_invalid_neighbors_roi_and_preserved_inactive_seeds(self):
        cs={c['name']:c for c in fixture_inputs()}
        for name,count in [('normal_bits_nan',89),('depth_bits_nan',85),('alpha_bits_nan',85),('roi_bits_nan',89)]:
            self.assertEqual(reference(cs[name])['finals'][2],count,name)
        c=cs['roi_center_excluded_receiver_live'];r=reference(c)
        self.assertEqual(r['outputs']['grad_normal_bits'][65],value(c['seed_normal_bits'][65]))
        self.assertNotEqual(r['outputs']['grad_depth_bits'][65],value(c['seed_depth_bits'][65]))
        for name in ('count63','all_roi_zero','loss_weight_0.0'):
            c=cs[name];r=reference(c)
            for field in ('normal','depth','alpha'):
                self.assertEqual([bits(v) for v in r['outputs']['grad_'+field+'_bits']],c['seed_'+field+'_bits'])

    def test_independent_decimal_objective_finite_differences(self):
        c=next(x for x in fixture_inputs() if x['name']=='ordinary_zero_seed')
        baseline=reference(c,'decimal');h=Decimal('0.000001')
        for field in ('normal','depth','alpha'):
            for index in (14,65,90):
                old=Decimal.from_float(value(c[field+'_bits'][index]))
                plus=reference(c,'decimal',frozen=baseline,perturbed={(field,index):old+h})['mathematical_objective']
                minus=reference(c,'decimal',frozen=baseline,perturbed={(field,index):old-h})['mathematical_objective']
                fd=float((plus-minus)/(2*h));want=baseline['outputs']['grad_'+field+'_bits'][index]
                self.assertLessEqual(abs(fd-want),POLICY['finite_difference'][0]+POLICY['finite_difference'][1]*abs(want),(field,index,fd,want))

    def test_additivity_and_order_enumeration_are_not_forced_equality(self):
        cs=fixture_inputs();seeded=reference(cs[0],'double');twice=reference(cs[2],'double')
        for field in ('normal','depth','alpha'):
            for seed,one,two in zip(cs[0]['seed_'+field+'_bits'],seeded['outputs']['grad_'+field+'_bits'],twice['outputs']['grad_'+field+'_bits']):
                self.assertAlmostEqual(two-value(seed),2*(one-value(seed)),delta=1e-11)
        orders=possible_orders(bits(-.02),list(map(bits,[-555.5556030273438,555.5555419921875,-0.])))
        self.assertEqual(len(orders),6)
        self.assertIn(0xbca48000,{x['result_bits'] for x in orders})
        # Test an intentionally differing transport pair. It is parser/audit
        # input only, not CUDA evidence, and remains an observed difference.
        a={'name':'authored_transport_probe',**{k:[0] for k in ARRAYS},'workspace_after_words':[],'padding_words':[]}
        b=copy.deepcopy(a);b['grad_depth_bits']=[1]
        result=repeat_differences([[a],[b]])
        self.assertFalse(result['raw_arrays_equal']);self.assertEqual(len(result['differences']),1)

    def test_no_capture_without_explicit_slot_grant(self):
        before=list((ROOT/'attempts').iterdir())
        with self.assertRaises(ValueError):controller.capture(ROOT/'not-prepared','0'*64,False)
        self.assertEqual(list((ROOT/'attempts').iterdir()),before)

    def test_exact_identity_admission_and_uncertainty_refusals(self):
        rows=[];identities=[]
        for pid,path in zip((1272,1280),admission.POLICY['allow_resolved_executables']):
            rows.append(dict(pid=pid,reported_executable=path))
            identities.append(dict(pid=pid,process_image_path=path,resolved_file_path='\\\\?\\'+path,
                creation_time_before=7,creation_time_after=7,active=True,file_sha256='a'*64,file_bytes=4096))
        good=dict(gpu=dict(name='NVIDIA GeForce RTX 2080',utilization_percent=0,used_mib=21,total_mib=8192),
                  process_rows=rows,identities=identities,elapsed_seconds=.2)
        self.assertEqual(admission.decision(good),(True,[]))
        for field,v in [('process_image_path','dwm.exe'),('resolved_file_path',r'C:\Temp\dwm.exe'),
                        ('active',False),('creation_time_after',8),('file_sha256',''),('file_bytes',0)]:
            q=copy.deepcopy(good);q['identities'][0][field]=v;self.assertFalse(admission.decision(q)[0])
        for field,v in [('utilization_percent',11),('used_mib',1025),('total_mib',22)]:
            q=copy.deepcopy(good);q['gpu'][field]=v;self.assertFalse(admission.decision(q)[0])
        q=copy.deepcopy(good);q['query_error']='unknown';self.assertFalse(admission.decision(q)[0])

    def test_cpp_bounded_loader_parser_only(self):
        folder=Path(tempfile.mkdtemp(prefix='parser-only-',dir=ROOT/'validation'))
        c=next(copy.deepcopy(x) for x in fixture_inputs() if x['name']=='empty_0x0')
        c.update(wrapper_skip=1,stats_partial_words=[],finals_bits=[CANARY]*6,loss_partial_words=[],
            first_grad_normal_bits=[],first_grad_depth_bits=[],first_grad_alpha_bits=[],
            grad_normal_bits=[],grad_depth_bits=[],grad_alpha_bits=[],loss_bits=[CANARY])
        data=binary_fixture([c]);path=folder/'parser-only-not-cuda.bin';path.write_bytes(data)
        source=folder/'loader.cpp';source.write_text('''#include "mac_normal_consistency_cuda_fixture.hpp"
#include <iostream>
int main(int argc,char**argv){try{if(argc!=3)return 9;auto c=mac_normal_consistency_cuda_fixture::load(argv[1],std::stoull(argv[2]));
std::cout<<c.size()<<" cases parsed; no GPU initialized\\n";return 0;}catch(const std::exception& e){std::cerr<<e.what();return 2;}}
''')
        exe=folder/'loader';command=['/opt/homebrew/opt/llvm/bin/clang++','-std=c++20','-Wall','-Wextra','-Werror','-I'+str(ROOT),str(source),'-o',str(exe)]
        p=subprocess.run(command,capture_output=True,text=True,timeout=30);self.assertEqual(p.returncode,0,p.stderr)
        p=subprocess.run([str(exe),str(path),str(fnv64(data))],capture_output=True,text=True,timeout=5);self.assertEqual(p.returncode,0,p.stderr)
        wrong=subprocess.run([str(exe),str(path),'1'],capture_output=True,text=True,timeout=5);self.assertEqual(wrong.returncode,2)
        for label,altered in [('truncated',data[:-1]),('trailing',data+b'X'),('badcount',data[:8]+struct.pack('<I',257)+data[12:])]:
            bad=folder/('authored-corruption-'+label+'.bin');bad.write_bytes(altered)
            q=subprocess.run([str(exe),str(bad),str(fnv64(altered))],capture_output=True,text=True,timeout=5);self.assertEqual(q.returncode,2)
        (folder/'validation.json').write_bytes(canonical(dict(command=command,compiler_stderr='',stdout=p.stdout,authority='CPU-only parser inputs; no CUDA results'))+b'\n')


@unittest.skipUnless(os.environ.get('NORMAL_CONSISTENCY_CUDA_CAPTURE'),'actual capture not selected')
class ActualCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=Path(os.environ['NORMAL_CONSISTENCY_CUDA_CAPTURE'])
        cls.raw=json.loads((cls.path/'raw-remote-result.json').read_text())
        cls.request=json.loads((cls.path/'request.json').read_text())
        cls.runs=[json.loads((cls.path/f'run-{i}.json').read_text()) for i in (1,2)]

    def test_source_request_flags_artifact_identity(self):
        import base64
        r=self.raw;self.assertEqual(r['stage'],'complete')
        self.assertEqual(self.request,controller.verify_prepared(Path(r['prepared'])))
        self.assertEqual(r['request_sha256'],sha((self.path/'request.json').read_bytes()))
        self.assertEqual(self.request['source'],prepare_source());self.assertEqual(self.request['numeric_policy'],POLICY)
        self.assertEqual(r['build']['nvrtc_version'],[12,8])
        self.assertEqual(r['build']['options'][:3],['--std=c++20','--gpu-architecture=sm_75','--use_fast_math'])
        self.assertEqual(r['host']['driver']['device_name'],'NVIDIA GeForce RTX 2080')
        self.assertEqual(r['host']['driver']['compute_capability'],[7,5]);self.assertEqual(r['downloaded_bytes_this_run'],0)
        for p in r['packages']:
            self.assertTrue(p['cache_used']);self.assertEqual(p['verified_sha256'],p['sha256'])
        for ext,rec in r['build']['artifacts'].items():
            data=(self.path/('compiled.'+ext)).read_bytes();self.assertEqual(sha(data),rec['sha256'])
            self.assertEqual(data,base64.b64decode(rec['base64'],validate=True))
        for rec in r['build']['dlls']+[r['host']['driver']]:self.assertRegex(rec['sha256'],r'^[0-9a-f]{64}$')
        flags=json.loads((self.path/'compiler-provenance.json').read_text())
        self.assertEqual(flags['flags_sha256'],sha(canonical(r['build']['options'])))

    def test_preflight_raw_identities_and_released_slot(self):
        p=self.raw['preflight'];self.assertEqual(admission.decision(p),(True,[]))
        self.assertEqual(p['policy'],admission.POLICY)
        for row,identity in zip(p['process_rows'],p['identities']):
            self.assertEqual(admission.normalized(row['reported_executable']),admission.normalized(identity['process_image_path']))
            self.assertIn(identity['process_image_path'],admission.POLICY['allow_resolved_executables'])
            self.assertEqual(identity['creation_time_before'],identity['creation_time_after'])
        self.assertTrue(self.raw['slot_status']['slot_released']);self.assertFalse(self.raw['slot_status']['retry_planned'])
        self.assertTrue(self.raw['supervisor_child_completed']);self.assertFalse(self.raw['supervisor_child_timeout_killed'])

    def test_raw_mutations_canaries_authorities_hashes_and_binary(self):
        for i,run in enumerate(self.runs,1):
            self.assertEqual(len(run),len(self.request['inputs']))
            self.assertEqual((self.path/f'fixtures-run-{i}.bin').read_bytes(),binary_fixture(run))
            self.assertEqual(sha(canonical(run)),self.raw['repeat_sha256'][i-1])
            for c,inp in zip(run,self.request['inputs']):
                self.assertEqual(c['input_sha256'],inp['input_sha256'])
                for name in ('normal_bits','depth_bits','alpha_bits','roi_bits','seed_normal_bits','seed_depth_bits','seed_alpha_bits'):
                    self.assertEqual(c[name],inp[name])
                a=audit_case(c);self.assertTrue(a['structural_passed'],(c['name'],a['structural_errors']))
                if c['route']==1:self.assertEqual(c['finals_bits'],run[c['frozen_from_index']]['finals_bits'])
                for name in ('normal','depth','alpha','roi','grad_normal','grad_depth','grad_alpha','loss'):
                    self.assertEqual(c['device_payload_sha256'][name],sha(words_bytes(c[name+'_bits'])))
                self.assertEqual(c['device_payload_sha256']['workspace'],sha(words_bytes(c['workspace_after_words'])))
        self.assertLessEqual(self.raw['peak_owned_device_payload_bytes'],1048576)

    def test_actual_differences_and_cpu_models_preserved_not_waived(self):
        observed=json.loads((self.path/'numeric-observations.json').read_text())
        self.assertEqual(observed,dict(policy=POLICY,runs=[[audit_case(c) for c in run] for run in self.runs]))
        self.assertEqual(json.loads((self.path/'repeat-differences.json').read_text()),repeat_differences(self.runs))
        self.assertEqual(json.loads((self.path/'cancellation-observations.json').read_text()),cancellation_report(self.runs))
        # Deliberately no assertion of repeat equality or universal numerical pass.
        # Source atomic order may differ; preserve every actual discrepancy.

    def test_immutable_evidence_manifest(self):
        self.assertGreater(len(verify_manifest(self.path)['files']),10)

if __name__=='__main__':unittest.main()
