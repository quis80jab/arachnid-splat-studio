"""CPU-only post-capture integrity tests; no remote/GPU actions.

These assert preservation of measured values, not their numerical acceptance.
"""
import collections
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from normal_consistency_common import ROOT, bits, value, sha, fnv64, canonical

CAPTURE = ROOT/'evidence/20260921T014159930094Z'


class ObservationTests(unittest.TestCase):
    def test_postcapture_report_and_previous_delivery_immutability(self):
        from normal_consistency_report import build_report
        report=json.loads((ROOT/'CAPTURE-PROVENANCE.json').read_text())
        self.assertEqual(report,build_report())
        for name,digest in report['immutable_files_sha256'].items():
            self.assertEqual(sha((ROOT/name).read_bytes()),digest,name)
        previous=Path('/Users/ben/work/lichtfeld-ssi-cuda-staging')
        manifest=(ROOT/'reviewed/previous_ssi_delivery_manifest.txt').read_text()
        self.assertEqual(len(manifest.splitlines()),131)
        for line in manifest.splitlines():
            digest,name=line.split('  ',1)
            self.assertEqual(sha((previous/name).read_bytes()),digest,name)

    def test_actual_small_depth_words_and_atomic_order_diagnosis(self):
        observations=json.loads((CAPTURE/'cancellation-observations.json').read_text())
        for r in observations:
            row=next(x for x in r['rows'] if x['pixel']==14)
            self.assertEqual(row['actual_grad_depth_bits'],0xbca4211d)
            self.assertEqual(row['models']['double']['rounded_bits'],0xbca3d70a)
            self.assertEqual(row['models']['fp32_gather']['rounded_bits'],0xbca48000)
            self.assertEqual(r['actual_isolated_grad_depth14_bits'],[0xc40ae38f,0x440ae38f,0xb784746c])
            self.assertTrue(r['actual_depth14_in_isolated_order_set'])
            possible={x['result_bits'] for x in r['fp32_serial_orders']}
            self.assertEqual(possible,{0xbca4211d,0xbca40000})
            self.assertNotIn(row['models']['fp32_gather']['rounded_bits'],possible)
        # Distinct CPU geometry/FMA/atomic questions, no equality waiver.

    def test_repeat_variation_and_unmodified_policy(self):
        r=json.loads((CAPTURE/'repeat-differences.json').read_text())
        self.assertFalse(r['raw_arrays_equal'])
        self.assertEqual(sum(len(x['raw_word_differences']) for x in r['differences']),270)
        self.assertEqual(len({x['case'] for x in r['differences']}),10)
        self.assertEqual({x['field'] for x in r['differences']},
                         {'grad_depth_bits','grad_alpha_bits','first_grad_depth_bits','first_grad_alpha_bits'})
        self.assertNotIn('small_depth_exact_seeded',{x['case'] for x in r['differences']})
        summary=json.loads((CAPTURE/'summary.json').read_text())
        self.assertEqual(summary['numeric_policy_sha256'],'a1a4814ec648902203e7732ae03b5ac749d2e5624b7325925645adfda9cccdd3')
        self.assertEqual([len(x) for x in summary['numeric_discrepancy_cases']],[45,45])
        self.assertFalse(summary['apple_executed']);self.assertFalse(summary['full_trainer_parity'])

    def test_ptx_atoms_fma_and_library_hashes_are_recorded(self):
        result=json.loads((CAPTURE/'raw-remote-result.json').read_text())
        ptx=(CAPTURE/'compiled.ptx').read_text()
        self.assertEqual(set(re.findall(r'\.entry\s+(\w+)\(',ptx)),set(result['build']['lowered_names'].values()))
        for opcode in ('atom.global.add.f32','fma.rn.ftz.f32','div.approx.ftz.f32','sqrt.approx.ftz.f32','add.f64'):
            self.assertIn(opcode,ptx)
        expected={'nvrtc64_120_0.dll':'02d2d7ef4690bf1a55dda1d3ac94c86ce8d16920071c87bcd3e70e94ef346e93',
                  'nvrtc-builtins64_128.dll':'a7afa2a40cbd3f922a33d8bf71c13cb26ca707c7016a9bc5fcde36759ba668f5',
                  'nvcuda.dll':'3fe38dc3b7eb45f4c364d87df01dbf1c224c5ffd96b542cea8c0dca215330b84'}
        for rec in result['build']['dlls']+[result['host']['driver']]:
            self.assertEqual(rec['sha256'],expected[rec['path'].split('\\')[-1]])

    def test_bounded_cpp_loader_reads_both_distinct_actual_fixtures(self):
        folder=Path(tempfile.mkdtemp(prefix='actual-loader-',dir=ROOT/'validation'))
        source=folder/'loader.cpp';source.write_text('''#include "capture_binding.hpp"
#include <iostream>
int main(int argc,char**argv){try{
 if(argc!=1 && argc!=3)return 9;
 auto cases=argc==1?mac_normal_consistency_cuda_fixture::load_captured():
     mac_normal_consistency_cuda_fixture::load(argv[1],std::stoull(argv[2]));
 unsigned executed=0,frozen=0,skips=0;
 for(const auto& c:cases){executed+=c.kernel_executed;frozen+=c.route==1;skips+=!c.kernel_executed;}
 if(cases.size()!=119 || executed!=114 || frozen!=4 || skips!=5 || cases[0].grad_depth_bits.at(14)!=0xbca4211du)return 3;
 std::cout<<"PASS actual fixture: 119 cases / 114 kernel / 4 frozen / 5 host skips; gradD14=0xbca4211d\\n";
 return 0;}catch(const std::exception&e){std::cerr<<e.what();return 2;}}
''')
        exe=folder/'loader';command=['/opt/homebrew/opt/llvm/bin/clang++','-std=c++20','-Wall','-Wextra','-Werror',
            '-I'+str(ROOT),'-I'+str(CAPTURE),str(source),'-o',str(exe)]
        result=subprocess.run(command,capture_output=True,text=True,timeout=30);self.assertEqual(result.returncode,0,result.stderr)
        binding=subprocess.run([str(exe)],capture_output=True,text=True,timeout=5);self.assertEqual(binding.returncode,0,binding.stderr)
        outputs=[]
        for i in (1,2):
            path=CAPTURE/f'fixtures-run-{i}.bin';data=path.read_bytes()
            result=subprocess.run([str(exe),str(path),str(fnv64(data))],capture_output=True,text=True,timeout=5)
            self.assertEqual(result.returncode,0,result.stderr)
            outputs.append(dict(repeat=i,fixture_sha256=sha(data),fnv64=fnv64(data),stdout=result.stdout))
        self.assertNotEqual(outputs[0]['fixture_sha256'],outputs[1]['fixture_sha256'])
        (folder/'validation.json').write_bytes(canonical(dict(authority='CPU-only parsing of actual raw fixture; no native GPU comparison',
            compile_command=command,binding_stdout=binding.stdout,repeats=outputs))+b'\n')


if __name__=='__main__':unittest.main()
