"""Bounded request/result envelope validation; reusable before any device work."""
from primitive_normal_common import *

BOUNDS=dict(cases=192,primitives=2048,aggregate_primitives=8192,launches_per_repeat=640,
            maximum_owned_device_bytes=1048576,repeats=2,preflight_seconds=12,
            remote_process_seconds=90,capture_ssh_seconds=105,total_remote_seconds=117,
            response_bytes=32000000,stderr_bytes=65536,compiler_artifact_bytes=2000000)
REQUEST_KEYS=set(('schema_version','pinned_ref','reference_kind','attempt_identity','source','inputs','packages',
 'numeric_policy','execution_admission','guards','canary','array_fields','input_fields','output_fields',
 'metadata_fields','not_validated','bounds','original_source_wrapper_executed','owned_code_sha256'))

def digest_string(h):
    if not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h) or h=='0'*64:
        raise ValueError('Nonzero lowercase SHA256 required')
    return h

def check_workload(cases,outputs=False,parser_test=False):
    if type(cases)!=list or not 1<=len(cases)<=MAX_CASES:raise ValueError('Workload case count')
    names=set();total=launches=0
    for c in cases:
        check_case(c,outputs,parser_test)
        if c['name'] in names:raise ValueError('Duplicate case name')
        names.add(c['name']);total+=c['n'];launches+=1+2*c['applications']
        if total>8192 or launches>640:raise ValueError('Aggregate workload bound')
    return dict(cases=len(cases),primitives=total,launches_per_repeat=launches)

def validate_request(r,expected_inputs,expected_source,expected_packages,expected_admission,expected_exclusions,owned_names):
    if type(r)!=dict or set(r)!=REQUEST_KEYS:raise ValueError('Request schema keys')
    if type(r['schema_version'])!=int or r['schema_version']!=1 or r['pinned_ref']!=PIN or r['reference_kind']!='extracted_pinned_cuda_kernels_nvrtc':raise ValueError('Request schema/pin')
    if r['bounds']!=BOUNDS or any(type(v)!=int for v in r['bounds'].values()):raise ValueError('Fixed resource limits')
    if r['original_source_wrapper_executed'] is not False:raise ValueError('Unexecuted wrapper claim')
    a=r['attempt_identity']
    import datetime,uuid
    if type(a)!=dict or set(a)!={'uuid','prepared_at_utc'} or str(uuid.UUID(a['uuid']))!=a['uuid']:raise ValueError('Attempt identity')
    if datetime.datetime.fromisoformat(a['prepared_at_utc']).utcoffset()!=datetime.timedelta(0):raise ValueError('UTC attempt time')
    for key,expected in [('source',expected_source),('packages',expected_packages),('numeric_policy',POLICY),('execution_admission',expected_admission),('not_validated',expected_exclusions),('guards',GUARDS),('canary',CANARY),('array_fields',list(ARRAYS)),('input_fields',list(INPUTS)),('output_fields',list(OUTPUTS)),('metadata_fields',list(META))]:
        if canonical(r[key])!=canonical(expected):raise ValueError('Request drift: '+key)
    check_workload(r['inputs'])
    if canonical(r['inputs'])!=canonical(expected_inputs):raise ValueError('Exact input workload mismatch')
    if set(r['owned_code_sha256'])!=set(owned_names):raise ValueError('Owned source inventory')
    for h in r['owned_code_sha256'].values():digest_string(h)
    if len(canonical(r))>MAX_FILE:raise ValueError('Request byte bound')
    return True
