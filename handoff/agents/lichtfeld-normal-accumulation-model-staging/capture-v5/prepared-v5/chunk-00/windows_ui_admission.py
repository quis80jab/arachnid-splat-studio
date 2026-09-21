# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only Windows process-image admission, independent of numerical policy.

This module contains no CUDA loading/launching, downloads or process mutation.
The controller sends its exact source in the one fresh SSH preflight.
"""
import csv
import datetime
import io
import json
import ntpath
import time

POLICY = {
    'revision': 'windows-ui-exact-image-v2',
    'supersedes': 'zero-compute-app-rows-v1',
    'reason': 'Coordinator-authorized execution-admission adjustment: follow-up rows were Windows LogonUI.exe and dwm.exe UI contexts. Permit only freshly verified exact System32 executable identities; no numerical-tolerance or source changes.',
    'gpu_name': 'NVIDIA GeForce RTX 2080',
    'max_utilization_percent': 10,
    'max_used_mib': 1024,
    'min_free_mib': 256,
    'allow_resolved_executables': [r'C:\Windows\System32\LogonUI.exe', r'C:\Windows\System32\dwm.exe'],
    'identity_requirement': 'NVML full path == QueryFullProcessImageNameW == GetFinalPathNameByHandleW of the opened executable, exact case-insensitive allowlist match; process active with stable creation time. Record on-disk executable SHA256 and size, not a memory/signature attestation.',
    'uncertainty': 'Any malformed/unknown row, failed query, inaccessible identity/file, unexpected path, exited process, duplicate PID, budget overrun or unknown GPU refuses. No retries.',
    'max_process_rows': 32,
    'max_executable_bytes': 32*1024*1024,
    'query_seconds_each': 5,
    'preflight_seconds': 12,
    'mutations': 'None: read-only NVIDIA queries, process query handles and executable file reads; no termination, restart, service/driver changes or installation.',
}


def normalized(path):
    if not isinstance(path,str) or not path or '\0' in path:return None
    if path.startswith('\\\\?\\'):path=path[4:]
    # Refuse drive-relative/UNC/device paths. Do not accept a basename alone.
    if len(path)<4 or path[1:3]!=':\\' or path.startswith('\\\\'):return None
    return ntpath.normcase(ntpath.normpath(path))


def decision(report,policy=POLICY):
    errors=[]
    if report.get('query_error'):errors.append('query_or_identity_uncertainty')
    gpu=report.get('gpu',{})
    if gpu.get('name')!=policy['gpu_name']:errors.append('gpu_identity')
    for field in ('utilization_percent','used_mib','total_mib'):
        if type(gpu.get(field)) is not int or gpu[field]<0:errors.append('gpu_metric_'+field)
    if not errors:
        if gpu['utilization_percent']>policy['max_utilization_percent']:errors.append('gpu_utilization')
        if gpu['used_mib']>policy['max_used_mib']:errors.append('gpu_used_memory')
        if gpu['total_mib']-gpu['used_mib']<policy['min_free_mib']:errors.append('gpu_free_memory')
    rows=report.get('process_rows');identities=report.get('identities')
    if not isinstance(rows,list) or not isinstance(identities,list):return False,errors+['missing_process_inventory']
    if len(rows)>policy['max_process_rows'] or len(rows)!=len(identities):errors.append('process_identity_count')
    allowed={normalized(p) for p in policy['allow_resolved_executables']}
    pids=set()
    for row,identity in zip(rows,identities):
        pid=row.get('pid')
        if type(pid) is not int or not 0<pid<=0xffffffff or pid in pids:errors.append('process_pid');continue
        pids.add(pid)
        if identity.get('pid')!=pid or identity.get('error'):errors.append('unresolved_pid_'+str(pid));continue
        names=[normalized(row.get('reported_executable')),normalized(identity.get('process_image_path')),normalized(identity.get('resolved_file_path'))]
        if any(x not in allowed for x in names) or len(set(names))!=1:errors.append('nonallowlisted_or_mismatched_image_'+str(pid))
        if identity.get('active') is not True or identity.get('creation_time_before')!=identity.get('creation_time_after'):
            errors.append('process_lifetime_uncertainty_'+str(pid))
        if type(identity.get('creation_time_before')) is not int or identity['creation_time_before']<=0:errors.append('process_creation_time_'+str(pid))
        digest=identity.get('file_sha256','');size=identity.get('file_bytes',0)
        if len(digest)!=64 or any(x not in '0123456789abcdef' for x in digest) or type(size) is not int or not 0<size<=policy['max_executable_bytes']:
            errors.append('file_identity_uncertainty_'+str(pid))
    if report.get('elapsed_seconds',1e9)>policy['preflight_seconds']:errors.append('preflight_time_budget')
    return not errors,errors


def query_identity(pid):
    import ctypes as C
    from ctypes import wintypes as W
    import hashlib
    import msvcrt
    import os
    if os.name!='nt':raise RuntimeError('Windows identity verification required')
    k=C.WinDLL('kernel32',use_last_error=True)
    def bind(name,types,result):
        f=getattr(k,name);f.argtypes=types;f.restype=result;return f
    open_process=bind('OpenProcess',[W.DWORD,W.BOOL,W.DWORD],W.HANDLE)
    close=bind('CloseHandle',[W.HANDLE],W.BOOL)
    image=bind('QueryFullProcessImageNameW',[W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)],W.BOOL)
    times=bind('GetProcessTimes',[W.HANDLE,C.POINTER(W.FILETIME),C.POINTER(W.FILETIME),C.POINTER(W.FILETIME),C.POINTER(W.FILETIME)],W.BOOL)
    exit_code=bind('GetExitCodeProcess',[W.HANDLE,C.POINTER(W.DWORD)],W.BOOL)
    final_path=bind('GetFinalPathNameByHandleW',[W.HANDLE,W.LPWSTR,W.DWORD,W.DWORD],W.DWORD)
    def failed(operation):raise OSError(C.get_last_error(),operation+' failed; identity uncertain')
    def creation(handle):
        values=[W.FILETIME() for _ in range(4)]
        if not times(handle,*(C.byref(x) for x in values)):failed('GetProcessTimes')
        return (values[0].dwHighDateTime<<32)|values[0].dwLowDateTime
    handle=open_process(0x1000,False,pid) # PROCESS_QUERY_LIMITED_INFORMATION, no mutation rights
    if not handle:failed('OpenProcess query-limited')
    r={'pid':pid,'handle_rights':'PROCESS_QUERY_LIMITED_INFORMATION (0x1000)'}
    try:
        r['creation_time_before']=creation(handle)
        buf=C.create_unicode_buffer(32768);length=W.DWORD(len(buf))
        if not image(handle,0,buf,C.byref(length)):failed('QueryFullProcessImageNameW')
        r['process_image_path']=buf.value
        # Refuse non-allowlisted process identity before reading any other file.
        if normalized(buf.value) not in {normalized(x) for x in POLICY['allow_resolved_executables']}:
            raise RuntimeError('Process image is not an allowed System32 UI executable')
        with open(buf.value,'rb') as stream:
            stat=os.fstat(stream.fileno());r['file_bytes']=stat.st_size
            if not 0<stat.st_size<=POLICY['max_executable_bytes']:raise RuntimeError('Executable size outside bound')
            actual=C.create_unicode_buffer(32768)
            length=final_path(W.HANDLE(msvcrt.get_osfhandle(stream.fileno())),actual,len(actual),0)
            if not 0<length<len(actual):failed('GetFinalPathNameByHandleW')
            r['resolved_file_path']=actual.value
            r['file_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
            after=os.fstat(stream.fileno())
            if (after.st_size,after.st_mtime_ns,after.st_ino)!=(stat.st_size,stat.st_mtime_ns,stat.st_ino):
                raise RuntimeError('Executable changed during read-only identity verification')
            r['file_identity']={'file_id':stat.st_ino,'mtime_ns':stat.st_mtime_ns}
        r['creation_time_after']=creation(handle);code=W.DWORD()
        if not exit_code(handle,C.byref(code)):failed('GetExitCodeProcess')
        r['exit_code']=code.value;r['active']=code.value==259
        return r
    finally:close(handle)


def preflight():
    import subprocess
    start=time.monotonic()
    r={'policy':POLICY,'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'queries':[],'process_rows':[],'identities':[]}
    def query(fields):
        command=['nvidia-smi',fields,'--format=csv,noheader,nounits']
        p=subprocess.run(command,capture_output=True,text=True,timeout=POLICY['query_seconds_each'])
        rec={'command':command,'exit_code':p.returncode,'raw_stdout':p.stdout,'raw_stderr':p.stderr}
        if len(p.stdout)>16384 or len(p.stderr)>16384:raise RuntimeError('NVIDIA query output bound')
        r['queries'].append(rec)
        if p.returncode:raise RuntimeError('NVIDIA query failed')
        return list(csv.reader(io.StringIO(p.stdout)))
    try:
        gpu=query('--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total')
        if len(gpu)!=1 or len(gpu[0])!=5:raise RuntimeError('GPU query shape uncertainty')
        name,driver,util,used,total=[x.strip() for x in gpu[0]]
        r['gpu']={'name':name,'driver':driver,'utilization_percent':int(util),'used_mib':int(used),'total_mib':int(total)}
        rows=query('--query-compute-apps=pid,process_name,used_memory')
        if len(rows)>POLICY['max_process_rows']:raise RuntimeError('Process query row bound')
        for row in rows:
            if len(row)!=3:raise RuntimeError('Malformed process query row')
            pid,path,memory=[x.strip() for x in row]
            if not pid.isdecimal() or not 0<int(pid)<=0xffffffff:raise RuntimeError('Unknown process PID')
            r['process_rows'].append({'pid':int(pid),'reported_executable':path,'reported_used_memory':memory,'raw_fields':row})
        for row in r['process_rows']:
            try:r['identities'].append(query_identity(row['pid']))
            except Exception as e:r['identities'].append({'pid':row['pid'],'error':type(e).__name__+': '+str(e)})
    except Exception as e:r['query_error']=type(e).__name__+': '+str(e)
    r['elapsed_seconds']=time.monotonic()-start
    r['idle_enough'],r['refusal_reasons']=decision(r)
    r['compute_process_count']=len(r['process_rows'])
    return r

if __name__=='__main__':print(json.dumps(preflight(),sort_keys=True,allow_nan=False))
