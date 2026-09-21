"""Offline structural audit. No invented CUDA or Apple results, no bound adjustment."""
import base64
from primitive_normal_common import *
from primitive_normal_protocol import BOUNDS,check_workload,digest_string

def binary_fixture(cases,repeat,request_sha,source_sha,policy_sha,parser_test=False):
    check_workload(cases,True,parser_test)
    if type(repeat)!=int or repeat not in (1,2):raise ValueError('Fixture repeat')
    out=bytearray(TEST_MAGIC if parser_test else MAGIC)
    out+=struct.pack('<III',1,len(cases),repeat)
    for h in (request_sha,source_sha,policy_sha):
        digest_string(h)
        out+=bytes.fromhex(h)
    for c in cases:
        name=c['name'].encode('ascii');out+=struct.pack('<I',len(name))+name
        out+=words_bytes([c[k] for k in META])
        for k in ARRAYS:out+=struct.pack('<I',len(c[k]))+words_bytes(c[k])
    if len(out)>MAX_FILE:raise ValueError('Fixture byte bound')
    return bytes(out)

def audit_run(originals,run):
    check_workload(originals);check_workload(run,True)
    if len(run)!=len(originals):raise ValueError('Capture count')
    for original,c in zip(originals,run):
        if set(c)!=set(original)|set(META)|set(OUTPUTS)|{'launches','readonly_after','guards','device_payload_sha256','output_sha256','authority_notes'}:raise ValueError('Captured case field inventory')
        if set(c['readonly_after'])!=set(INPUTS) or set(c['output_sha256'])!=set(ARRAYS):raise ValueError('Readback/hash inventory')
        for key in original:
            if c[key]!=original[key]:raise ValueError('Input/request metadata drift: '+key)
        for key in INPUTS:
            if c['readonly_after'][key]!=original[key]:raise ValueError('Device input mutation: '+key)
        if len(c['launches'])!=1+2*c['applications']:raise ValueError('Launch count')
        sequence=['forward']+['backward','accumulate']*c['applications']
        if c['launches']!=[dict(kernel=k,groups=c['groups'],threads=256) for k in sequence]:raise ValueError('Launch sequence')
        expected_buffers=set(INPUTS)|set(OUTPUTS)-{'first_accumulation_bits'}
        if set(c['guards'])!=expected_buffers:raise ValueError('Guard inventory')
        for guards in c['guards'].values():
            if guards!={'prefix':GUARDS,'suffix':GUARDS}:raise ValueError('Device canary changed')
        for key in ARRAYS:
            if c['output_sha256'][key]!=sha(words_bytes(c[key])):raise ValueError('Output word hash')
        if set(c['device_payload_sha256'])!=expected_buffers:raise ValueError('Device payload inventory')
        for key in expected_buffers:
            if c['device_payload_sha256'][key]!=sha(words_bytes(c[key])):raise ValueError('Device payload hash')
        if c['applications']==1 and c['first_accumulation_bits']!=c['accumulation_bits']:raise ValueError('Single application snapshot drift')
        for i in range(c['n']):
            visible=bool(c['tiles_words'][2*i]|c['tiles_words'][2*i+1])
            if c['backward_written'][i]!=int(visible) or (not visible and c['forward_written'][i]):raise ValueError('Source visible-path authority')
            if not c['forward_written'][i] and c['normal_bits'][3*i:3*i+3]!=c['seed_normal_bits'][3*i:3*i+3]:raise ValueError('Unwritten forward changed')
            if not visible:
                for key in ('first_accumulation_bits','accumulation_bits'):
                    if c[key][4*i:4*i+4]!=c['seed_quaternion_bits'][4*i:4*i+4]:raise ValueError('Invisible additive seed changed')
                for key in ('raw_quaternion_bits','clamped_quaternion_bits'):
                    if c[key][4*i:4*i+4]!=[0]*4:raise ValueError('Unwritten raw initialization changed')
            for flag,key in [('forward_written','forward_trace_words'),('backward_written','backward_trace_words')]:
                if not c[flag][i] and c[key][14*i:14*i+14]!=[CANARY]*14:raise ValueError('Unwritten trace changed')
    return True

def differences(runs):
    result=[]
    for a,b in zip(*runs):
        for field in OUTPUTS:
            for i,(x,y) in enumerate(zip(a[field],b[field])):
                if x!=y:result.append(dict(case=a['name'],field=field,index=i,run1=x,run2=y))
    return result

def audit_provenance(request,result):
    if request['bounds']!=BOUNDS:raise ValueError('Resource policy drift')
    if result.get('request_sha256')!=sha(canonical(request)+b'\n') or result.get('source_sha256')!=request['source']['sha256'] or result.get('pinned_ref')!=PIN:raise ValueError('Expected capture provenance')
    if result.get('schema_version')!=1 or result.get('reference_kind')!='extracted_pinned_cuda_kernels_nvrtc':raise ValueError('Remote schema/authority')
    if result.get('supervisor_child_started') is not True or result.get('supervisor_child_completed') is not True or result.get('supervisor_child_timeout_killed') is not False:raise ValueError('Child completion not proven')
    if result.get('downloaded_bytes_this_run')!=0 or type(result.get('peak_owned_device_payload_bytes'))!=int or not 0<result['peak_owned_device_payload_bytes']<=BOUNDS['maximum_owned_device_bytes']:raise ValueError('Capture resource bound')
    packages=result.get('packages',[])
    if len(packages)!=len(request['packages']):raise ValueError('Package inventory')
    for original,observed in zip(request['packages'],packages):
        if any(observed.get(k)!=v for k,v in original.items() if k!='archive') or observed.get('cache_used') is not True or observed.get('verified_sha256')!=original['sha256']:raise ValueError('Unverified cached package')
        meta=observed.get('wheel_metadata',{})
        if (meta.get('Name'),meta.get('Version'),meta.get('Author-email'))!=(original['name'],original['version'],'compute_installer@nvidia.com'):raise ValueError('Wheel metadata mismatch')
    host=result.get('host',{});driver=host.get('driver',{})
    if type(host.get('python_utf8_mode'))!=int or host['python_utf8_mode']!=1 or host.get('stdin_encoding')!='utf-8' or host.get('stdout_encoding')!='utf-8':raise ValueError('Explicit Python UTF-8 startup required')
    if str(host.get('machine','')).lower()!='scanstation2' or not str(host.get('os','')).startswith('Windows-'):raise ValueError('Expected Windows reference host')
    if driver.get('compute_capability')!=[7,5] or driver.get('device_ordinal')!=0 or driver.get('device_name')!='NVIDIA GeForce RTX 2080' or type(driver.get('api_version'))!=int or driver['api_version']<12080:raise ValueError('Reference device/driver')
    digest_string(driver.get('sha256'))
    if not str(driver.get('path','')).replace('\\','/').lower().endswith('/system32/nvcuda.dll'):raise ValueError('Driver path')
    build=result['build'];options=build.get('options',[])
    if build.get('nvrtc_version')!=[12,8] or len(options)!=4 or options[:3]!=['--std=c++20','--gpu-architecture=sm_75','--use_fast_math'] or not options[3].startswith('--include-path=') or not options[3].replace('\\','/').endswith('/dependencies/nvidia/cuda_cccl/include'):raise ValueError('NVRTC options/version')
    if set(build.get('lowered_names',{}))!=set(request['source']['symbols']) or any(not isinstance(v,str) or not 1<=len(v)<=1024 for v in build['lowered_names'].values()):raise ValueError('Lowered kernel names')
    if len(build.get('dlls',[]))!=2:raise ValueError('Compiler DLL inventory')
    for dll in build['dlls']:
        digest_string(dll['sha256'])
        if type(dll['bytes'])!=int or not 0<dll['bytes']<=150000000:raise ValueError('Compiler DLL bytes')
    if not isinstance(build.get('compiler_log'),str) or len(build['compiler_log'].encode())>2000000:raise ValueError('Compiler log bound')
    if set(build.get('artifacts',{}))!={'cubin','ptx'}:raise ValueError('Compiler artifact inventory')
    decoded={}
    for kind,artifact in build['artifacts'].items():
        digest_string(artifact['sha256'])
        if type(artifact['bytes'])!=int or not 0<artifact['bytes']<=BOUNDS['compiler_artifact_bytes'] or len(artifact['base64'])>2666672:raise ValueError('Artifact byte bound')
        data=base64.b64decode(artifact['base64'],validate=True)
        if len(data)!=artifact['bytes'] or sha(data)!=artifact['sha256']:raise ValueError('Compiler artifact hash')
        decoded[kind]=data
    # Artifacts are retained as bytes; offline audit is not a substitute for NVRTC.
    if result.get('cases')!=len(request['inputs']) or len(result.get('timings',[]))!=2*len(request['inputs']):raise ValueError('Completed workload metadata')
    for repeat in range(2):
        for c,timing in zip(request['inputs'],result['timings'][repeat*len(request['inputs']):(repeat+1)*len(request['inputs'])]):
            elapsed=timing.get('synchronized_host_seconds')
            if timing.get('repeat')!=repeat+1 or timing.get('case')!=c['name'] or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or not 0<=elapsed<=90:raise ValueError('Timing metadata')
    return decoded

def binding_text(fixtures,request_sha,source_sha,policy_sha):
    binding='// From audited actual capture; hashes identify trusted local evidence, not untrusted claims.\n#pragma once\n#include "mac_primitive_normal_cuda_fixture.hpp"\nnamespace primitive_normal_capture {\n'
    for item in fixtures:
        for h in (item['sha256'],request_sha,source_sha,policy_sha):digest_string(h)
        # JSON escaping is also valid C++ string escaping for these ASCII paths.
        path=json.dumps(item['path'],ensure_ascii=True)
        digests=','.join('mac_primitive_normal_cuda_fixture::digest_hex("'+h+'")' for h in (item['sha256'],request_sha,source_sha,policy_sha))
        binding+=f'inline auto load_run_{item["repeat"]}() {{return mac_primitive_normal_cuda_fixture::load({path},{{{digests},{item["repeat"]},false}});}}\n'
    return binding+'}\n'

def finalize(folder,request,result):
    runs=result.get('runs',[])
    if len(runs)!=2 or not result.get('supervisor_child_completed') or result.get('status')!='actual_cuda_executed_pending_offline_audit':
        summary=dict(status='no_complete_actual_cuda_pair',structural_passed=False,cuda_runs_retained=len(runs),full_parity=False)
        (folder/'summary.json').write_bytes(canonical(summary)+b'\n');manifest(folder);return summary
    decoded=audit_provenance(request,result)
    identities=[sha(canonical(run)) for run in runs]
    if identities!=result['repeat_sha256'] or (identities[0]==identities[1]) is not result['repeat_equal']:raise ValueError('Repeat identity')
    # All structural/provenance checks precede publishing any actual fixture/binding.
    for run in runs:audit_run(request['inputs'],run)
    fixtures=[];payloads=[]
    for repeat,run in enumerate(runs,1):
        data=binary_fixture(run,repeat,result['request_sha256'],request['source']['sha256'],sha(canonical(POLICY)))
        name=f'fixtures-run-{repeat}.bin';payloads.append((name,data))
        fixtures.append(dict(path=str(folder/name),bytes=len(data),sha256=sha(data),fnv64=fnv64(data),repeat=repeat))
    diff=differences(runs)
    summary=dict(status='two_actual_cuda_workloads_structurally_valid_native_comparison_pending',structural_passed=True,
        cases=len(request['inputs']),launches_per_repeat=sum(1+2*c['applications'] for c in request['inputs']),
        actual_cuda_runs=2,repeat_equal=result['repeat_equal'],differing_output_words=len(diff),fixtures=fixtures,
        source_sha256=request['source']['sha256'],request_sha256=result['request_sha256'],policy_sha256=sha(canonical(POLICY)),
        apple_executed=False,full_parity=False,source_visibility_generated=False,original_wrapper_executed=False)
    payloads += [('run-'+str(i+1)+'.json',canonical(run)+b'\n') for i,run in enumerate(runs)]
    payloads += [('compiled.'+kind,data) for kind,data in decoded.items()]
    payloads += [('compiler-provenance.json',canonical(result['build'])+b'\n'),('compiler.log',result['build']['compiler_log'].encode()),
                 ('repeat-differences.json',canonical(diff)+b'\n'),('summary.json',canonical(summary)+b'\n'),
                 ('capture_binding.hpp',binding_text(fixtures,result['request_sha256'],request['source']['sha256'],sha(canonical(POLICY))).encode())]
    for name,data in payloads:
        with (folder/name).open('xb') as stream:stream.write(data)
    manifest(folder);return summary
