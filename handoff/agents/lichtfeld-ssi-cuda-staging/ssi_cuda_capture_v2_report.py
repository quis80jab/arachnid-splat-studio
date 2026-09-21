"""Pure offline summary of immutable actual evidence; no GPU/network imports.

Running this file creates CAPTURE-V2-PROVENANCE.json exclusively, once.
build_report() is deterministic and read-only for offline verification.
"""
import collections
import datetime
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True
import cuda_ssi_depth_reference as o

CAPTURE = o.ROOT / 'evidence/20260921T010304005880Z'
PREPARED = o.ROOT / 'prepared/20260921T010248872588Z'


def build_report():
    def read(name):
        return json.loads((CAPTURE / name).read_text())
    r = read('raw-remote-result.json')
    req = read('request.json')
    summary = read('summary.json')
    observations = read('numeric-observations.json')
    run, audits = r['runs'][0], observations['runs'][0]
    per_case = []
    for c, audit in zip(run, audits):
        per_case.append({
            'name': c['name'], 'kernel_executed': bool(c['kernel_executed']),
            'native_expectation_metadata_only': c['native_expectation'],
            'finite_policy_passed': audit['numeric_policy_passed'],
            'loss_raw_words': c['loss_bits'],
            'loss_decoded_display_only': repr(o.value(c['loss_bits'][0])),
            'nonfinite_indices': audit['nonfinite_indices'],
            'reference_error': audit['reference_error'],
            'fields': [{
                'field': d['field'],
                'rounded_bit_difference_entries': len(d['rounded_bit_differences']),
                'outside_policy_entries': len(d['outside_policy']),
                'max_finite_abs_error': d['max_finite_abs_error'],
            } for d in audit['numeric']],
        })
    ptx = (CAPTURE / 'compiled.ptx').read_text()
    observed_opcodes = collections.Counter(re.findall(r'^\s*(\w+(?:\.\w+)+)\s', ptx, re.M))
    begin = datetime.datetime.fromisoformat(r['preflight']['checked_at_utc'])
    end = datetime.datetime.fromisoformat(r['slot_status']['device_phase_finished_at_utc'])
    files = {str(p.relative_to(o.ROOT)): o.sha(p.read_bytes())
             for folder in (CAPTURE, PREPARED) for p in sorted(folder.iterdir()) if p.is_file()}
    return {
        'schema_version': 1,
        'authority': 'Offline integrity/observation summary derived from actual immutable CUDA capture. This is not an Apple comparison or a new execution.',
        'pinned_ref': o.PIN, 'capture': str(CAPTURE), 'prepared': str(PREPARED),
        'request_sha256': r['request_sha256'], 'parent_request_sha256': r['parent_request_sha256'],
        'source_sha256': r['source_sha256'],
        'numeric_policy_sha256': o.sha(o.canonical(req['numeric_policy'])),
        'admission_policy_sha256': o.sha(o.canonical(req['execution_admission'])),
        'compiler_options': r['build']['options'],
        'compiler_options_sha256': o.sha(o.canonical(r['build']['options'])),
        'hash_serialization': 'JSON-valued hashes use UTF-8 json.dumps(sort_keys=True,separators=(comma,colon),allow_nan=False) without a trailing newline. File hashes include exact bytes including newlines.',
        'compiler_log_sha256': o.sha((CAPTURE / 'compiler.log').read_bytes()),
        'compiler_version': r['build']['nvrtc_version'],
        'libraries': [*r['build']['dlls'], r['host']['driver']],
        'artifacts': {k: {n: v for n, v in rec.items() if n != 'base64'}
                      for k, rec in r['build']['artifacts'].items()},
        'lowered_names': r['build']['lowered_names'],
        'observed_ptx_opcodes': dict(sorted(observed_opcodes.items())),
        'packages': r['packages'], 'downloaded_bytes_this_run': r['downloaded_bytes_this_run'],
        'device': r['host']['driver'], 'preflight': r['preflight'], 'slot': r['slot_status'],
        'supervisor_child_completed': r['supervisor_child_completed'],
        'supervisor_child_timeout_killed': r['supervisor_child_timeout_killed'],
        'owned_device_payload_peak_bytes': r['peak_owned_device_payload_bytes'],
        'bounds_unchanged': req['bounds'],
        'elapsed_preflight_to_slot_release_seconds': (end - begin).total_seconds(),
        'summed_synchronized_host_case_seconds': sum(t['synchronized_host_seconds'] for t in r['timings']),
        'timing_authority': 'Host wall times include dispatch/transfers/synchronization; not CUDA-event timings or a performance benchmark.',
        'repeat_equal': r['repeat_equal'], 'repeat_sha256': r['repeat_sha256'],
        'fixture_sha256': summary['fixture_sha256'], 'fixture_fnv64': summary['fixture_fnv64'],
        'fixture_bytes': (CAPTURE / 'fixtures-run-1.bin').stat().st_size,
        'case_count': len(run), 'kernel_cases': sum(c['kernel_executed'] for c in run),
        'launches_per_repeat': sum(len(c['launches']) for c in run),
        'finite_policy_pass_cases_per_repeat': sum(a['numeric_policy_passed'] for a in audits),
        'numeric_discrepancy_cases_per_repeat': summary['numeric_discrepancy_cases'][0],
        'authored_metadata_skips': [c['name'] for c in run if not c['kernel_executed']],
        'rounded_bit_difference_entries_per_repeat': sum(len(d['rounded_bit_differences']) for a in audits for d in a['numeric']),
        'outside_policy_entries_per_repeat': sum(len(d['outside_policy']) for a in audits for d in a['numeric']),
        'count_units': 'Each binary64 value is one comparison entry containing two raw words; counts include intermediate snapshots and nonfinite policy observations, not unique pixels.',
        'per_case': per_case, 'detachment': read('detachment-observations.json'),
        'exclusions': r['not_validated'], 'source_inventory': req['source']['sources'],
        'immutable_files_sha256': files,
    }


if __name__ == '__main__':
    target = o.ROOT / 'CAPTURE-V2-PROVENANCE.json'
    with target.open('xb') as stream:
        stream.write(o.canonical(build_report()) + b'\n')
    print(target)
