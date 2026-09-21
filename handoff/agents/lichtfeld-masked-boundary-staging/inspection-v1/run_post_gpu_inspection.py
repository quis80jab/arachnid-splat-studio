#!/usr/bin/env python3
"""CPU-only execution of the four post-GPU inspection checks the consumed masked
CLI request declared but never reached (its matrix stopped at the zero-alpha
moment gate). Uses the unchanged binary's `--inspect-resume-json` mode, which
returns before Vulkan initialization, on the GENUINE artifacts of run
gpu-9580d29744624f24ae08d668de507c1e. Reuses the frozen harness's own request
builder, refusal checker and inspection auditor unchanged; only the process
invocation is re-implemented here (owned process group, 12 s wall, no retry).
Nothing inside the consumed run or prepared directories is written.
"""
import copy
import datetime
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

IV = Path('/Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1')
sys.path.insert(0, str(IV))
import harness as H  # noqa: E402  (module import only; harness.main is not run)
from artifact_checks import checkpoint, require, sha  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = IV / 'runs/gpu-9580d29744624f24ae08d668de507c1e'
PREPARED = IV / 'prepared/20260921T060504084846Z-67955765'
WALL = 12.0


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def invoke(binary, args):
    t0 = time.time()
    child = subprocess.Popen([binary, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, cwd=str(HERE), env={'PATH': '/usr/bin:/bin'})
    reason = 'exit'
    try:
        out, err = child.communicate(timeout=WALL)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        out, err = child.communicate()
        reason = 'timeout'
    return dict(argv=[binary, *args], returncode=child.returncode, reason=reason, stdout=out.decode(errors='replace'), stderr=err.decode(errors='replace'), seconds=time.time() - t0)


def main():
    out = HERE / 'evidence-v1'
    out.mkdir(exist_ok=False)
    request = json.loads((PREPARED / 'request.json').read_bytes())
    binding = request['binary']
    binary = Path(binding['path'])
    actual = H.stable_file(binary, 512 * 1024 * 1024, False)[0]
    require({k: actual[k] for k in ('path', 'bytes', 'sha256')} == {k: binding[k] for k in ('path', 'bytes', 'sha256')}, 'executable differs from the consumed request binding')
    build = binding['buildIdentity']
    inputs = PREPARED / 'inputs'
    labels = request['postGPU']
    require(labels == ['masked-flags-refusal', 'masked-kind-refusal', 'unmasked-real-inspection', 'unmasked-recipe-mismatch'], 'unexpected postGPU labels')
    results = {}
    for label in labels:
        masked = label.startswith('masked-')
        case = next(c for c in H.gpu_cases() if c['name'] == ('zero-opacity' if masked else 'unmasked-l1'))
        cp = RUN / ('output-' + case['name']) / 'state.lfapple'
        ds = inputs / ('gpu-' + case['name']) / 'dataset.json'
        args = H.recipe_args(case if label == 'masked-flags-refusal' else H.gpu_cases()[-3])
        cpb = checkpoint(H.stable_file(cp)[1])
        recipe = copy.deepcopy(cpb['metadata']['schedule_state']['recipe'])
        if label == 'unmasked-recipe-mismatch':
            recipe['adam_epsilon'] = 1e-12
        req = H.inspect_request(binding, cp, ds, args, recipe)
        path = out / (label + '.request.json')
        H.put(path, encode(req))
        result = invoke(str(binary), ['--inspect-resume-json', str(path)])
        record = dict(label=label, case=case['name'], checkpoint=str(cp), request_sha256=sha(path.read_bytes()), **result)
        try:
            if label == 'unmasked-real-inspection':
                record['audit'] = H.audit_inspection(result, req, build)
                record['outcome'] = 'audited-complete-inspection'
            else:
                message = ('unsupported, duplicate or malformed recipe argument' if label == 'masked-flags-refusal'
                           else 'masked dataset requires explicit --mask-mode' if masked
                           else 'expected recipe differs from native parsed recipe')
                H.check_refusal(result, message, out / ('forbidden-' + label))
                record['outcome'] = 'specific-refusal'
                record['expected_message'] = message
            record['passed'] = True
        except Exception as e:  # keep the failure, never retry
            record['passed'] = False
            record['error'] = type(e).__name__ + ': ' + str(e)
        results[label] = record
        H.put(out / (label + '.result.json'), encode(record))
        print(label, 'rc', result['returncode'], result['reason'], '%.2fs' % result['seconds'], 'PASS' if record['passed'] else 'FAIL', record.get('error', ''))
    require(H.stable_file(binary, 512 * 1024 * 1024, False)[0] == actual, 'executable changed during run')
    summary = dict(schema='apple-masked-post-gpu-inspection-cpu-v1', run=str(RUN), prepared=str(PREPARED), binary=binding,
                   executed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), gpuInitialized=False,
                   labels={k: dict(passed=v['passed'], outcome=v.get('outcome'), returncode=v['returncode'], seconds=v['seconds']) for k, v in results.items()},
                   all_passed=all(v['passed'] for v in results.values()), fullParity=False, cudaCheckpointTransfer=False, maskedContinuation=False)
    H.put(out / 'summary.json', encode(summary))
    print(json.dumps(summary['labels'], indent=1), 'all_passed', summary['all_passed'])


if __name__ == '__main__':
    main()
