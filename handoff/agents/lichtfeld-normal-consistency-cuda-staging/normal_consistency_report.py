"""Deterministic offline capture inventory; no network, GPU or evidence rewrites."""
import collections
import datetime
import json
import re
from normal_consistency_common import *

CAPTURE=ROOT/'evidence/20260921T014159930094Z'
PREPARED=ROOT/'prepared/20260921T014135871838Z'


def build_report():
    def read(name): return json.loads((CAPTURE/name).read_text())
    raw=read('raw-remote-result.json');request=read('request.json');summary=read('summary.json')
    observations=read('numeric-observations.json');differences=read('repeat-differences.json')
    ptx=(CAPTURE/'compiled.ptx').read_text()
    inventories={str(path.relative_to(ROOT)):sha(path.read_bytes()) for folder in (CAPTURE,PREPARED)
                 for path in sorted(folder.iterdir()) if path.is_file()}
    repeat_fields={}
    for field in ('grad_depth_bits','grad_alpha_bits'):
        rows=[word for d in differences['differences'] if d['field']==field for word in d['raw_word_differences']]
        repeat_fields[field]=dict(distinct_receiver_components=len(rows),
            maximum_absolute_difference=max((abs(value(x['run1_word'])-value(x['run2_word'])) for x in rows),default=0),
            maximum_same_sign_ulp_difference=max((abs(x['run1_word']-x['run2_word']) for x in rows),default=0))
    per_case=[]
    for case in observations['runs'][0]:
        models={}
        for mode,model in case['cpu_models'].items():
            models[mode]=dict(finite_policy_passed=model['finite_policy_passed'],error=model['error'],
                fields=[dict(field=d['field'],rounded_difference_entries=len(d['rounded_bit_differences']),
                    outside_policy_entries=len(d['outside_policy']),maximum_finite_absolute_error=d['max_finite_abs_error']) for d in model['fields']])
        per_case.append(dict(case=case['name'],structural_passed=case['structural_passed'],models=models))
    return dict(schema_version=1,authority='Offline inventory of actual immutable capture and separate CPU diagnostics; no Apple execution.',
        pinned_ref=PIN,summary=summary,prepared=str(PREPARED),capture=str(CAPTURE),
        source_inventory=request['source']['sources'],source_excerpts=[{k:v for k,v in e.items() if k!='text'} for e in request['source']['excerpts']],
        admission=raw['preflight'],slot=raw['slot_status'],host=raw['host'],packages=raw['packages'],
        compiler=read('compiler-provenance.json'),
        artifacts={ext:{k:v for k,v in rec.items() if k!='base64'} for ext,rec in raw['build']['artifacts'].items()},
        lowered_names=raw['build']['lowered_names'],
        observed_ptx_opcodes=dict(sorted(collections.Counter(re.findall(r'^\s*(\w+(?:\.\w+)+)\s',ptx,re.M)).items())),
        exact_source_numeric_policy_unchanged=True,numeric_policy_sha256=sha(canonical(POLICY)),
        hash_format='File SHA256 hashes include exact bytes; JSON hashes use canonical sorted compact UTF-8 JSON with no newline.',
        downloaded_bytes=raw['downloaded_bytes_this_run'],peak_owned_device_payload_bytes=raw['peak_owned_device_payload_bytes'],
        preflight_to_slot_release_seconds=(datetime.datetime.fromisoformat(raw['slot_status']['device_phase_finished_at_utc'])-
                                          datetime.datetime.fromisoformat(raw['preflight']['checked_at_utc'])).total_seconds(),
        synchronized_case_host_seconds=sum(t['synchronized_host_seconds'] for t in raw['timings']),
        timing_scope=raw['timing_scope'],
        fixtures=[dict(repeat=i,path=str(CAPTURE/f'fixtures-run-{i}.bin'),bytes=(CAPTURE/f'fixtures-run-{i}.bin').stat().st_size,
                       sha256=sha((CAPTURE/f'fixtures-run-{i}.bin').read_bytes()),fnv64=fnv64((CAPTURE/f'fixtures-run-{i}.bin').read_bytes())) for i in (1,2)],
        numeric_cases=per_case,
        finite_policy_pass_cases_by_repeat={mode:[sum(c['cpu_models'].get(mode,{}).get('finite_policy_passed',False) for c in run)
                                                 for run in observations['runs']] for mode in ('double','fp32_gather','fp32_scatter')},
        repeat_case_names=sorted({d['case'] for d in differences['differences']}),
        repeat_field_records=len(differences['differences']),
        repeat_raw_word_observations=sum(len(d['raw_word_differences']) for d in differences['differences']),
        repeat_unique_output_components=len({(d['case'],d['field'].removeprefix('first_'),w['index']) for d in differences['differences'] for w in d['raw_word_differences']}),
        repeat_fields=repeat_fields,repeat_count_explanation='First and final snapshots both retained. For varying cases applications=1, so270 word observations represent135 distinct receiver components.',
        cancellation=read('cancellation-observations.json'),exclusions=raw['not_validated'],immutable_files_sha256=inventories)


if __name__=='__main__':
    path=ROOT/'CAPTURE-PROVENANCE.json'
    with path.open('xb') as stream:stream.write(canonical(build_report())+b'\n')
    print(path)
