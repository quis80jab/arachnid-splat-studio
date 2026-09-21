#!/usr/bin/env python3
"""Offline preparation/admission; device execution needs this request's new grant.

Reuses the byte-identical parent comparator; no central build, remote command,
process discovery, installation, numeric-policy change, or automatic retry.
"""
import argparse
import datetime
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = Path('/Users/ben/work/lichtfeld-local-build/training')
PARENT = Path('/Users/ben/dev/arachnid-lichtfeld')
CAPTURE = Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f'
BASELINE = 'efe39f2cb03ede87f622c6b9fa86b96498a58868fd0147ac30a46c7df35fe3f6'
BINARY_SHA = 'ed3ba4fa9d6723ecfe6bce5a7c307e58722c8235466282dd3c4fb32209c682c0'
FIXTURES = [
    ('fixtures-run-1.bin', 'a9ad8da50eef6d0eeefb461e920115daf4247cf1e071f31ced8e29114a6bb669', '17612836410702631837'),
    ('fixtures-run-2.bin', 'acdde4bd8c30b4fed3b5750370d24024c147d4a11234b9ff5ee4ea066d3fd301', '6568609268283255781'),
]
STAGES = ('stats', 'finalize', 'gradient', 'loss', 'gather')
LIMITS = dict(slot_seconds=60, device_seconds_total=30, attempts=1, apple_repeats=2,
              fixture_cases_per_repeat=119, pixels_per_case=1056,
              evaluate_calls_per_repeat_upper=117, dispatches_total_upper=1170,
              session_budget_bytes=256 * 1024 * 1024,
              report_bytes_each=16 * 1024 * 1024, log_bytes_total=256 * 1024)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def scoped(path):
    result = Path(path).resolve()
    if not result.is_relative_to(HERE) or result == HERE:
        raise ValueError('New request/evidence must be a child of full-foundation-v1')
    return result


def command(prepared):
    args = [str(prepared / 'parent-comparator'), '--fixture', str(CAPTURE / FIXTURES[0][0]),
            '--sha256', FIXTURES[0][1], '--fnv64', FIXTURES[0][2],
            '--fixture2', str(CAPTURE / FIXTURES[1][0]), '--sha2562', FIXTURES[1][1],
            '--fnv642', FIXTURES[1][2], '--shader-dir', str(prepared / 'shaders'),
            '--report', '{REPORT}']
    return args


def source_audit():
    sys.path.insert(0, str(ROOT))
    from audit_rounding_v2 import verify_inputs
    provenance = verify_inputs()
    if BASELINE not in (BUILD / 'build_identity.hpp').read_text():
        raise ValueError('Parent build identity drift; new review required')
    base_path = PARENT / 'src/training/vulkan/shaders/normal_consistency.slang'
    base = base_path.read_text()
    expected = base.replace('#if NORMAL_CONSISTENCY_PASS == 0 || NORMAL_CONSISTENCY_PASS == 2\nfloat3 ray',
                            '#include "normal_depth_tangent.slangh"\n#if NORMAL_CONSISTENCY_PASS == 0 || NORMAL_CONSISTENCY_PASS == 2\nfloat3 ray')
    for axis, pos, neg in [('x', 'x+1,y', 'x-1,y'), ('y', 'x,y+1', 'x,y-1')]:
        p, m = (0, 1) if axis == 'x' else (2, 3)
        expected = expected.replace(
            f's.t{axis}=difference(scaled(ray({pos}),s.e[{p}]),scaled(ray({neg}),s.e[{m}]));',
            f's.t{axis}=source_depth_tangent(s.e[{p}],ray({pos}),s.e[{m}],ray({neg}));')
    if expected != (ROOT / 'normal_consistency.slang').read_text():
        raise ValueError('Candidate has changes beyond the two generic tangent expressions and include')
    for rel in ('src/training/vulkan/normal_consistency.cpp', 'src/training/vulkan/normal_consistency.hpp',
                'src/training/vulkan/shaders/normal_loss_soft64.slangh',
                'tests/mac_normal_consistency_cuda_fixture.hpp'):
        prior = ROOT / 'source-evidence/native' / rel
        if prior.exists() and sha(prior) != sha(PARENT / rel):
            raise ValueError('Foundation/reference drift: ' + rel)
    pin_path = 'src/training/kernels/normal_consistency_loss.cu'
    pinned = subprocess.run(['git', 'show', PIN + ':' + pin_path], cwd=PARENT,
                            capture_output=True, check=True, timeout=10).stdout
    if hashlib.sha256(pinned).hexdigest() != sha(ROOT / 'source-evidence/pinned' / pin_path):
        raise ValueError('Pinned source extraction mismatch')
    provenance['patch_scope'] = 'two tangent expressions plus helper; all other Foundation and comparator bytes unchanged'
    provenance['source_pin_sha256'] = hashlib.sha256(pinned).hexdigest()
    provenance['candidate_sha256'] = sha(ROOT / 'normal_consistency.slang')
    return provenance, base, expected


def prepare(out):
    out = scoped(out)
    provenance, base, candidate = source_audit()
    out.mkdir(exist_ok=False)
    policy = json.loads((HERE / 'acceptance-policy.json').read_text())
    if policy['exact_user_choice'] != 'Match pinned CUDA behavior; retain the mathematical deviation as a separate diagnostic.':
        raise ValueError('Acceptance policy drift')
    binary = BUILD / 'lichtfeld_mac_normal_consistency_cuda_test'
    if sha(binary) != BINARY_SHA:
        raise ValueError('Parent comparator binary drift')
    shutil.copy2(binary, out / 'parent-comparator')
    if sha(out / 'parent-comparator') != BINARY_SHA:
        raise ValueError('Comparator copy mismatch')
    (out / 'shaders').mkdir()
    (out / 'source').mkdir()
    for name in ('normal_consistency.slang', 'normal_depth_tangent.slangh', 'normal_loss_soft64.slangh'):
        shutil.copyfile(ROOT / name, out / 'source' / name)
    patch = ''.join(difflib.unified_diff(base.splitlines(True), candidate.splitlines(True),
                                       'a/src/training/vulkan/shaders/normal_consistency.slang',
                                       'b/src/training/vulkan/shaders/normal_consistency.slang'))
    patch += ''.join(difflib.unified_diff([], (ROOT / 'normal_depth_tangent.slangh').read_text().splitlines(True),
                                        '/dev/null', 'b/src/training/vulkan/shaders/normal_depth_tangent.slangh'))
    (out / 'candidate-only.patch').write_text(patch)
    slang = Path('/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc')
    validator = Path('/opt/homebrew/bin/spirv-val')
    disassembler = Path('/opt/homebrew/bin/spirv-dis')
    records = []
    for index, stage in enumerate(STAGES):
        output = out / 'shaders' / f'normal_consistency_{stage}.spv'
        args = [str(slang), str(out / 'source/normal_consistency.slang'), '-stage', 'compute',
                '-target', 'spirv', '-O', '-fp-mode', 'precise', '-line-directive-mode', 'none',
                '-entry', f'normal_consistency_{stage}_main', f'-DNORMAL_CONSISTENCY_PASS={index}',
                '-o', str(output)]
        result = subprocess.run(args, capture_output=True, text=True, timeout=30)
        (out / f'{stage}-compile.log').write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError('Isolated shader compilation failed: ' + stage)
        validation = subprocess.run([str(validator), str(output)], capture_output=True, text=True, timeout=10)
        (out / f'{stage}-validation.log').write_text(validation.stdout + validation.stderr)
        if validation.returncode:
            raise RuntimeError('SPIR-V validation failed: ' + stage)
        dis = subprocess.run([str(disassembler), str(output)], capture_output=True, text=True, check=True, timeout=10).stdout
        output.with_suffix('.spvasm').write_text(dis)
        fma_count = len(re.findall(r'\bFma\b', dis))
        if fma_count != (6 if stage in ('stats', 'gradient') else 0) or 'OpTypeFloat 64' in dis:
            raise ValueError('Unexpected explicit FMA count or native Float64 shader use')
        records.append(dict(stage=stage, command=args, sha256=sha(output), explicit_fma_count=fma_count,
                            validation_exit=validation.returncode))
    # Reuse the prior reviewed runtime input/alias inventory without rerunning an
    # executable or probing any device. Remove its task-local diagnostic inputs.
    previous = json.loads((ROOT / 'prepared-apple-v3/request.json').read_text())
    tracked = {Path(p) for p in previous['inputs'] if not Path(p).is_relative_to(ROOT)}
    tracked.update([Path(__file__), HERE / 'acceptance-policy.json', binary,
                    PARENT / 'src/training/vulkan/normal_consistency.cpp',
                    PARENT / 'src/training/vulkan/normal_consistency.hpp',
                    PARENT / 'tests/mac_normal_consistency_cuda_test.cpp',
                    PARENT / 'tests/mac_normal_consistency_cuda_fixture.hpp',
                    ROOT / 'normal_consistency.slang', ROOT / 'normal_depth_tangent.slangh',
                    ROOT / 'normal_loss_soft64.slangh', ROOT / 'source-evidence/pinned/src/training/kernels/normal_consistency_loss.cu',
                    ROOT / 'audit-20260921-v3/summary.json', slang.resolve(), validator.resolve(), disassembler.resolve()])
    tracked.update(slang.parent.parent.rglob('*.dylib'))
    tracked.update(p for p in out.rglob('*') if p.is_file())
    # This preserves the known runtime identities, rather than silently admitting
    # a changed library or renderer shader during new request preparation.
    for path in tracked:
        prior = previous['inputs'].get(str(path))
        if prior and sha(path) != prior:
            raise ValueError('Previously reviewed runtime/input drift: ' + str(path))
    aliases = dict(previous['aliases'])
    for alias, target in aliases.items():
        if str(Path(alias).resolve()) != target:
            raise ValueError('Runtime alias drift: ' + alias)
    run = json.loads((CAPTURE / 'run-1.json').read_text())
    if len(run) != 119 or max(c['width'] * c['height'] for c in run) != 1056:
        raise ValueError('Fixture workload differs')
    request = dict(schema='normal-consistency-full-foundation-request-v1', prepared_at=now(),
                   source_pin=PIN, baseline=BASELINE, limits=LIMITS, command=command(out),
                   policy=policy, aliases=aliases, environment=previous['environment'],
                   inputs={str(p): sha(p) for p in sorted(tracked)},
                   gpu_executed=False, remote_executed=False, central_build_executed=False,
                   authority='Unmodified parent full Foundation and comparator, only shader-dir candidate differs. Two native repeats versus both stored actual CUDA repeats. Frozen-final API gaps stay excluded.',
                   previous_predicted_cuda_failures=1668, numerical_failures_are_results_not_execution_retries=True)
    write(out / 'source-audit.json', dict(provenance=provenance, shader_checks=records,
                                        gpu_executed=False, central_build_executed=False))
    request['inputs'][str(out / 'source-audit.json')] = sha(out / 'source-audit.json')
    write(out / 'request.json', request)
    print('OFFLINE READY', out / 'request.json', 'SHA256', sha(out / 'request.json'))


def admit(path, expected):
    path = scoped(path)
    if sha(path) != expected:
        raise ValueError('Request SHA256 mismatch')
    request = json.loads(path.read_text())
    if request['schema'] != 'normal-consistency-full-foundation-request-v1' or request['source_pin'] != PIN or request['baseline'] != BASELINE or request['limits'] != LIMITS or request['command'] != command(path.parent):
        raise ValueError('Unreviewed request contract')
    for alias, target in request['aliases'].items():
        if str(Path(alias).resolve()) != target:
            raise ValueError('Admission alias drift: ' + alias)
    for name, digest in request['inputs'].items():
        if sha(name) != digest:
            raise ValueError('Admission input drift: ' + name)
    return request


def execute(path, expected):
    path = scoped(path)
    out = path.parent / 'attempt'
    out.mkdir(exist_ok=False)  # A refused admission also consumes this identity.
    start = time.monotonic()
    journal = dict(started_at=now(), request_sha256=expected, gpu_started=False,
                   gpu_slot_released=False, live_owned_child_processes=[], no_retry=True, runs=[])
    child = None
    try:
        request = admit(path, expected)
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(('VK_', 'MVK_', 'DYLD_', 'LFS_MAC_PREVIEW_')):
                env.pop(key)
        env.update(request['environment'])
        deadline = min(start + LIMITS['slot_seconds'], time.monotonic() + LIMITS['device_seconds_total'])
        for repeat in (1, 2):
            report = out / f'apple-full-repeat-{repeat}.json'
            args = [str(report) if x == '{REPORT}' else x for x in request['command']]
            log_path = out / f'device-{repeat}.log'
            def bounded():
                if time.monotonic() > deadline:
                    raise RuntimeError('Bounded total device timeout')
                if sum(p.stat().st_size for p in out.glob('device-*.log')) > LIMITS['log_bytes_total']:
                    raise RuntimeError('Bounded log bytes exceeded')
                if report.exists() and report.stat().st_size > LIMITS['report_bytes_each']:
                    raise RuntimeError('Bounded report bytes exceeded')
            bounded()
            with log_path.open('wb') as log:
                child = subprocess.Popen(args, cwd=BUILD, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                journal['gpu_started'] = True
                journal['live_owned_child_processes'] = [child.pid]
                write(out / 'journal.json', journal)
                while child.poll() is None:
                    bounded()
                    time.sleep(.025)
                code = child.wait()
            bounded()
            # Exit 1 is the existing comparator's measured numerical failure.
            # Preserve it and continue ONLY the predeclared deterministic repeat.
            if code not in (0, 1) or not report.is_file():
                raise RuntimeError('Comparator did not finish structurally; no retry')
            result = json.loads(report.read_text())
            if result.get('schema') != 'apple-cuda-normal-consistency-comparison-v1' or result.get('tolerances') != request['policy']['primary']['tolerances'] or (result['failures'] == 0) != (code == 0):
                raise RuntimeError('Comparator report contract differs; no retry')
            journal['runs'].append(dict(repeat=repeat, command=args, exit_code=code,
                                        checks=result['checks'], failures=result['failures'],
                                        report_sha256=sha(report), report_bytes=report.stat().st_size))
        journal['completed'] = True
        journal['primary_cuda_qualified'] = all(x['failures'] == 0 for x in journal['runs'])
    except BaseException as error:
        journal['error'] = str(error)
    finally:
        if child is not None:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)  # This owned comparator only.
            child.wait()
        journal.update(finished_at=now(), elapsed_seconds=time.monotonic() - start,
                       gpu_slot_released=True, live_owned_child_processes=[])
        write(out / 'gpu-slot-release.json', journal)
        print('GPU SLOT RELEASED; no live owned child; no retry:', out / 'gpu-slot-release.json', flush=True)
    if 'error' in journal:
        raise SystemExit(journal['error'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--request-sha256')
    parser.add_argument('--execute-after-coordinator-grant', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        if args.request or args.request_sha256 or args.execute_after_coordinator_grant:
            parser.error('Offline preparation cannot execute')
        prepare(args.prepare)
    elif not args.request or not args.request_sha256:
        parser.error('Exact request and SHA256 required')
    elif args.execute_after_coordinator_grant:
        execute(args.request, args.request_sha256)
    else:
        request = admit(args.request, args.request_sha256)
        print('PASS read-only admission;', len(request['inputs']), 'hashes; NO GPU execution')


if __name__ == '__main__':
    main()
