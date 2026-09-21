"""Offline checks of the consumed, actual CUDA capture. No network or GPU.

python3 -B -m unittest -v test_ssi_cuda_admission_v2 test_cuda_ssi_depth_capture_v2
The sole compiler invocation builds a CPU-only bounded binary loader in a NEW
validation directory. Original preparation, captures and validation stay immutable.
Numerical tests assert observation integrity, not that known discrepancies pass.
"""
import base64
import collections
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
import cuda_ssi_depth_reference as o
import cuda_ssi_depth_capture_v2 as controller
import ssi_cuda_admission_v2 as admission
import test_cuda_ssi_depth_fixture as previous

CAPTURE = o.ROOT / 'evidence/20260921T010304005880Z'
PREPARED = o.ROOT / 'prepared/20260921T010248872588Z'
REQUEST_SHA = '3018eeb2f3aeb723d6d640c67b22f380c7dc88226fa5caa1f9a410f3771d6bfe'
FLAGS_SHA = 'eaa7ee4b6cc4a4a5e6e15cbd76ff099fa9078a52ef21ea551785679bfbbe74e3'
FIXTURE_SHA = 'deb9c8532af9714d10805ca307194789fae3a5d70dfd739c03330667f3257bd8'
REPEAT_SHA = '4a7d03c7320570229648ab59227f9799c9bf1e1f34b12a8cbd67b03e3d89f28a'
DISCREPANCIES = ['m0_scale_nan', 'm0_shift_inf', 'm1_scale_nan', 'm1_shift_inf',
                 'subnormal_prior', 'subnormal_weight', 'sum_alpha_overflow',
                 'expected_depth_overflow', 'huge_residual', 'tiny_floor', 'floor_inf']


def read(name):
    return json.loads((CAPTURE / name).read_text())


class SourceAndReferenceTests(unittest.TestCase):
    # These original methods only read data or perform CPU math. The original
    # parser test is deliberately excluded: it rewrites frozen validation files.
    test_frozen_ssi_delivery_untouched = previous.PreparationTests.test_frozen_ssi_delivery_untouched
    test_source_full_blobs_and_verbatim_excerpts = previous.PreparationTests.test_source_full_blobs_and_verbatim_excerpts
    test_scaffold_cache_only_and_worker_separation = previous.PreparationTests.test_scaffold_cache_only_and_worker_separation
    test_cases_bits_schema_and_coverage = previous.PreparationTests.test_cases_bits_schema_and_coverage
    test_independent_objective_and_detached_finite_differences = previous.PreparationTests.test_independent_objective_and_detached_finite_differences
    test_source_skip_disable_clamp_and_fit_gate = previous.PreparationTests.test_source_skip_disable_clamp_and_fit_gate


class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = CAPTURE
        cls.result = read('raw-remote-result.json')
        cls.req = read('request.json')
        cls.summary = read('summary.json')
        cls.runs = [read(f'run-{i}.json') for i in (1, 2)]

    def test_fresh_request_preserves_source_policy_inputs_and_original_attempt(self):
        self.assertEqual(controller.assert_preserved(), 57)
        old = o.verify_prepared(controller.BASE)
        self.assertEqual(o.sha((CAPTURE / 'request.json').read_bytes()), REQUEST_SHA)
        self.assertEqual(o.verify_prepared(PREPARED), self.req)
        self.assertEqual(self.result['request_sha256'], REQUEST_SHA)
        self.assertEqual(self.result['parent_request_sha256'], controller.PARENT_HASH)
        self.assertNotEqual(REQUEST_SHA, controller.PARENT_HASH)
        self.assertEqual({k: v for k, v in self.req.items()
                          if k not in ('execution_admission', 'attempt_identity')}, old)
        self.assertEqual(self.req['source'], o.prepare_source())
        self.assertEqual(self.req['numeric_policy'], o.POLICY)
        for name in ('authored-worker.py', 'authored-bootstrap.py', 'extracted.cu'):
            self.assertEqual((PREPARED / name).read_bytes(), (controller.BASE / name).read_bytes())
        for field, name in [('controller_sha256', 'controller-at-capture.py'),
                            ('admission_code_sha256', 'admission-at-capture.py'),
                            ('transport_sha256', 'transport.py')]:
            self.assertEqual(self.result[field], o.sha((CAPTURE / name).read_bytes()))
        journal = json.loads((o.ROOT / 'attempts' / (REQUEST_SHA + '.json')).read_text())
        self.assertEqual(journal['admission_revision'], admission.POLICY['revision'])
        self.assertEqual(journal['parent_request_sha256'], controller.PARENT_HASH)

    def test_actual_preflight_verified_full_process_identities(self):
        p = read('preflight.json')
        self.assertEqual(p, read('preflight-response.json'))
        self.assertEqual(p, self.result['preflight'])
        self.assertEqual(p['policy'], admission.POLICY)
        self.assertEqual(admission.decision(p), (True, []))
        self.assertEqual(p['compute_process_count'], 2)
        self.assertEqual([x['pid'] for x in p['process_rows']], [1272, 1280])
        self.assertEqual([x['reported_executable'] for x in p['process_rows']],
                         admission.POLICY['allow_resolved_executables'])
        self.assertEqual(p['queries'][1]['raw_stdout'],
                         '1272, C:\\Windows\\System32\\LogonUI.exe, [N/A]\n'
                         '1280, C:\\Windows\\System32\\dwm.exe, [N/A]\n')
        for query in p['queries']:
            self.assertEqual(query['exit_code'], 0)
            self.assertEqual(query['raw_stderr'], '')
        for row, identity in zip(p['process_rows'], p['identities']):
            self.assertEqual(identity['exit_code'], 259)
            self.assertTrue(identity['active'])
            self.assertEqual(identity['creation_time_before'], identity['creation_time_after'])
            self.assertEqual(identity['handle_rights'], 'PROCESS_QUERY_LIMITED_INFORMATION (0x1000)')
            for name in ('process_image_path', 'resolved_file_path'):
                self.assertEqual(admission.normalized(identity[name]),
                                 admission.normalized(row['reported_executable']))
            self.assertRegex(identity['file_sha256'], r'^[0-9a-f]{64}$')
            self.assertGreater(identity['file_bytes'], 0)
            self.assertGreater(identity['file_identity']['file_id'], 0)

    def test_actual_compiler_libraries_artifacts_and_machine(self):
        r = self.result
        self.assertEqual(r['stage'], 'complete')
        self.assertEqual(r['reference_kind'], 'extracted_pinned_cuda_kernels_nvrtc')
        self.assertEqual(r['host']['driver']['device_name'], 'NVIDIA GeForce RTX 2080')
        self.assertEqual(r['host']['driver']['compute_capability'], [7, 5])
        self.assertEqual(r['build']['nvrtc_version'], [12, 8])
        self.assertEqual(r['build']['options'][:3],
                         ['--std=c++20', '--gpu-architecture=sm_75', '--use_fast_math'])
        self.assertEqual(o.sha(o.canonical(r['build']['options'])), FLAGS_SHA)
        self.assertEqual(r['downloaded_bytes_this_run'], 0)
        expected_packages = {
            'nvidia-cuda-nvrtc-cu12': '7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909',
            'nvidia-cuda-cccl-cu12': '33c87915430299b024f5c1426e757dd24ba497094caae7a6c3398b81d921e3ec'}
        self.assertEqual(len(r['packages']), 2)
        for package in r['packages']:
            self.assertTrue(package['cache_used'])
            self.assertEqual(package['verified_sha256'], expected_packages[package['name']])
            self.assertEqual(package['sha256'], package['verified_sha256'])
        expected_libraries = {
            'nvrtc64_120_0.dll': '02d2d7ef4690bf1a55dda1d3ac94c86ce8d16920071c87bcd3e70e94ef346e93',
            'nvrtc-builtins64_128.dll': 'a7afa2a40cbd3f922a33d8bf71c13cb26ca707c7016a9bc5fcde36759ba668f5',
            'nvcuda.dll': '3fe38dc3b7eb45f4c364d87df01dbf1c224c5ffd96b542cea8c0dca215330b84'}
        for library in [*r['build']['dlls'], r['host']['driver']]:
            self.assertEqual(library['sha256'], expected_libraries[library['path'].split('\\')[-1]])
        for ext, rec in r['build']['artifacts'].items():
            data = (CAPTURE / ('compiled.' + ext)).read_bytes()
            self.assertEqual(data, base64.b64decode(rec['base64'], validate=True))
            self.assertEqual(len(data), rec['bytes'])
            self.assertEqual(o.sha(data), rec['sha256'])
        self.assertEqual((CAPTURE / 'compiler.log').read_text(), r['build']['compiler_log'])
        ptx = (CAPTURE / 'compiled.ptx').read_text()
        self.assertEqual(set(re.findall(r'\.entry\s+(\w+)\(', ptx)),
                         set(r['build']['lowered_names'].values()))
        self.assertEqual(len(r['build']['lowered_names']), 9)
        for opcode in ('add.f64', 'fma.rn.f64', 'fma.rn.ftz.f32', 'div.approx.ftz.f32', 'setp.gt.ftz.f32'):
            self.assertIn(opcode, ptx)

    # Existing capture checks regenerate every structural/hash/numeric observation
    # without writing evidence or invoking remote commands.
    test_raw_repeats_canaries_mutations_and_binary = previous.ActualCaptureTests.test_raw_repeats_canaries_mutations_and_binary
    test_observations_preserve_discrepancies_without_reclassifying = previous.ActualCaptureTests.test_observations_preserve_discrepancies_without_reclassifying
    test_artifact_manifest = previous.ActualCaptureTests.test_artifact_manifest

    def test_repeat_launch_authority_and_payload_hashes(self):
        self.assertEqual(self.result['repeat_sha256'], [REPEAT_SHA, REPEAT_SHA])
        self.assertEqual(self.summary['cases'], 128)
        self.assertEqual(self.summary['kernel_cases'], 123)
        self.assertEqual(self.result['peak_owned_device_payload_bytes'], 25796)
        self.assertEqual(self.req['bounds'], {'cases': 256, 'pixels': 4096,
            'maximum_owned_device_bytes': 160000, 'repeats': 2, 'remote_process_seconds': 90})
        for run in self.runs:
            self.assertEqual(sum(len(c['launches']) for c in run), 730)
            self.assertEqual(collections.Counter(len(c['launches']) for c in run), {6: 121, 2: 2, 0: 5})
            for c in run:
                if c['kernel_executed']:
                    suffix = '_weighted' if c['weighted'] else '_unweighted'
                    sequence = ['gradient' + suffix, 'loss_reduce']
                    if c['route'] == 0:
                        sequence = ['primary' + suffix, 'primary_reduce', 'inverse' + suffix, 'alignment'] + sequence
                    self.assertEqual([x['kernel'] for x in c['launches']], sequence)
                    for launch in c['launches']:
                        self.assertEqual(launch['threads'], 256)
                        self.assertEqual(launch['groups'], 1 if launch['kernel'] in
                                         ('primary_reduce', 'alignment', 'loss_reduce') else c['groups'])
                else:
                    self.assertEqual(c['wrapper_refusal'], 1)
                    self.assertEqual(c['finals_authority'], 0)
                    self.assertTrue(any('Authored metadata skip' in a for a in c['host_actions']))
                for name, field in {'depth': 'depth_bits', 'alpha': 'alpha_bits', 'target': 'target_bits',
                                    'pixel_weight': 'pixel_weight_bits', 'grad_depth': 'grad_depth_bits',
                                    'grad_alpha': 'grad_alpha_bits', 'loss': 'loss_bits',
                                    'workspace': 'workspace_after_words'}.items():
                    self.assertEqual(c['device_payload_sha256'][name], o.sha(o.words_bytes(c[field])))

    def test_discrepancies_retained_and_not_promoted_to_finite_passes(self):
        observations = read('numeric-observations.json')
        for run, audits in zip(self.runs, observations['runs']):
            names = [c['name'] for c, a in zip(run, audits)
                     if c['kernel_executed'] and not a['numeric_policy_passed']]
            self.assertEqual(names, DISCREPANCIES)
            self.assertEqual(sum(a['numeric_policy_passed'] for a in audits), 112)
            self.assertTrue(all(a['reference_error'] is None for a in audits))
        self.assertEqual(self.summary['numeric_discrepancy_cases'], [DISCREPANCIES, DISCREPANCIES])
        self.assertEqual(self.summary['numeric_policy_sha256'],
                         '2bdc804901f735b23d3f8174acd9ebb8d0adcb99ec90103ef0775bf888eb8af8')
        self.assertEqual(self.summary['fixture_sha256'], FIXTURE_SHA)
        self.assertFalse(self.summary['apple_executed'])
        self.assertFalse(self.summary['full_trainer_parity'])
        # Frozen finals are actual same-repeat CUDA state, with different host
        # control from the source wrapper. Alpha FD itself was CPU-only.
        for detachment in read('detachment-observations.json'):
            self.assertTrue(detachment['depth_policy_passed'])
            self.assertTrue(detachment['alpha_policy_passed'])
            self.assertIn('NOT CUDA FD', detachment['alpha_authority'])
            self.assertIn('source full wrapper NOT executed', detachment['depth_authority'])

    def test_slot_released_and_no_live_isolated_child(self):
        slot = read('gpu-slot-release.json')
        self.assertTrue(slot['slot_released'])
        self.assertFalse(slot['retry_planned'])
        self.assertEqual(slot['cuda_runs_returned'], 2)
        self.assertIn('no live capture child', slot['child_state'])
        self.assertTrue(self.result['supervisor_child_completed'])
        self.assertFalse(self.result['supervisor_child_timeout_killed'])
        self.assertEqual(slot, self.result['slot_status'])

    def test_postcapture_inventory_reproduces_without_touching_evidence(self):
        import ssi_cuda_capture_v2_report as report
        saved = json.loads((o.ROOT / 'CAPTURE-V2-PROVENANCE.json').read_text())
        self.assertEqual(saved, report.build_report())
        self.assertEqual(saved['compiler_options_sha256'], FLAGS_SHA)
        self.assertEqual(saved['rounded_bit_difference_entries_per_repeat'], 14981)
        self.assertEqual(saved['outside_policy_entries_per_repeat'], 135)
        self.assertEqual(saved['finite_policy_pass_cases_per_repeat'], 112)
        for name, digest in saved['immutable_files_sha256'].items():
            self.assertEqual(o.sha((o.ROOT / name).read_bytes()), digest, name)

    def test_cpp_loader_actual_fixture_and_bounded_corruptions(self):
        validation = o.ROOT / 'validation-v2'
        validation.mkdir(exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix='loader-', dir=validation))
        source = directory / 'loader.cpp'
        source.write_text('''#include "capture_binding.hpp"
#include <iostream>
int main(int argc,char**argv) {
  try {
    if(argc!=1 && argc!=3)return 9;
    auto cases=argc==1?mac_ssi_depth_cuda_fixture::load_captured():
      mac_ssi_depth_cuda_fixture::load(argv[1],std::stoull(argv[2]));
    unsigned kernel=0,full=0,frozen=0,skips=0;
    for(const auto& c:cases){kernel+=c.kernel_executed;
      full+=c.kernel_executed && c.route==0;frozen+=c.route==1;skips+=!c.kernel_executed;}
    if(cases.size()!=128 || kernel!=123 || full!=121 || frozen!=2 || skips!=5)return 3;
    std::cout<<"PASS actual fixture: 128 cases, 123 kernel, 121 full, 2 frozen, 5 host skips\\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<e.what()<<"\\n";return 2;}
}
''')
        exe = directory / 'loader'
        command = ['/opt/homebrew/opt/llvm/bin/clang++', '-std=c++20', '-Wall', '-Wextra', '-Werror',
                   '-I' + str(o.ROOT), '-I' + str(CAPTURE), str(source), '-o', str(exe)]
        built = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(built.returncode, 0, built.stderr)
        good = subprocess.run([str(exe)], capture_output=True, text=True, timeout=5)
        self.assertEqual(good.returncode, 0, good.stderr)
        data = (CAPTURE / 'fixtures-run-1.bin').read_bytes()
        explicit = subprocess.run([str(exe), str(CAPTURE / 'fixtures-run-1.bin'),
                                   str(o.fnv64(data))], capture_output=True, text=True, timeout=5)
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertEqual(o.sha(data), FIXTURE_SHA)
        bad_hash = subprocess.run([str(exe), str(CAPTURE / 'fixtures-run-1.bin'), '1'],
                                  capture_output=True, text=True, timeout=5)
        self.assertEqual(bad_hash.returncode, 2)
        self.assertIn('checksum', bad_hash.stderr)
        name_len = struct.unpack_from('<I', data, 12)[0]
        meta_start = 16 + name_len
        def word(offset, value):
            return data[:offset] + struct.pack('<I', value) + data[offset + 4:]
        corruptions = {
            'truncated': data[:-1], 'trailing': data + b'X', 'magic': b'BADMAGIC' + data[8:],
            'count': word(8, 257), 'name': word(12, 129), 'shape': word(meta_start, 4097),
            'authority': word(meta_start + 4 * o.META.index('kernel_executed'), 0),
            'array_bound': word(meta_start + 4 * len(o.META), 8193),
        }
        checks = []
        for name, corrupted in corruptions.items():
            path = directory / ('parser-corruption-not-cuda-' + name + '.bin')
            path.write_bytes(corrupted)
            result = subprocess.run([str(exe), str(path), str(o.fnv64(corrupted))],
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 2, (name, result.stdout, result.stderr))
            checks.append({'case': name, 'rejected': True, 'reason': result.stderr.strip()})
        (directory / 'result.json').write_bytes(o.canonical({'authority': 'CPU-only loader validation; altered files are parser inputs, not CUDA evidence',
            'compile_command': command, 'stdout': good.stdout, 'compiler_stderr': built.stderr,
            'fixture_sha256': FIXTURE_SHA, 'wrong_checksum_rejected': True, 'corruptions': checks}) + b'\n')
        self.assertEqual(controller.assert_preserved(), 57)


if __name__ == '__main__':
    unittest.main()
