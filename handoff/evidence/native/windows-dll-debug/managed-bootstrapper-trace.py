#!/usr/bin/env python3
"""Inspect the managed-runtime failure without changing runtime or OS settings."""
import ctypes
from ctypes import wintypes as W
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import winreg


class GUID(ctypes.Structure):
    _fields_ = [('a', W.DWORD), ('b', W.WORD), ('c', W.WORD), ('d', ctypes.c_ubyte * 8)]

    @classmethod
    def parse(cls, s):
        import uuid
        return cls.from_buffer_copy(uuid.UUID(s).bytes_le)


def signature(path):
    class FILE(ctypes.Structure):
        _fields_ = [('size', W.DWORD), ('path', W.LPCWSTR), ('file', W.HANDLE), ('subject', W.LPVOID)]
    class DATA(ctypes.Structure):
        _fields_ = [('size', W.DWORD), ('policy', W.LPVOID), ('sip', W.LPVOID),
                    ('ui', W.DWORD), ('revoke', W.DWORD), ('choice', W.DWORD), ('file', ctypes.POINTER(FILE)),
                    ('action', W.DWORD), ('state', W.HANDLE), ('url', W.LPCWSTR), ('flags', W.DWORD), ('context', W.DWORD)]
    f = FILE(ctypes.sizeof(FILE), str(path), None, None)
    # No UI, use cached revocation only; retain the exact trust result.
    d = DATA(ctypes.sizeof(DATA), None, None, 2, 0, 1, ctypes.pointer(f), 1, None, None, 0x1000, 0)
    action = GUID.parse('00AAC56B-CD44-11d0-8CC2-00C04FC295EE')
    dll = ctypes.WinDLL('wintrust', use_last_error=True)
    dll.WinVerifyTrust.argtypes = [W.HWND, ctypes.POINTER(GUID), ctypes.POINTER(DATA)]
    dll.WinVerifyTrust.restype = W.LONG
    rc = dll.WinVerifyTrust(None, ctypes.byref(action), ctypes.byref(d))
    d.action = 2
    dll.WinVerifyTrust(None, ctypes.byref(action), ctypes.byref(d))
    return {'path': str(path), 'winVerifyTrust': f'0x{rc & 0xffffffff:08x}', 'cacheOnly': True}


def main():
    root = Path.home() / 'work/lichtfeld-parity-toolchain'
    data = {'capturedAt': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    class MEMORY(ctypes.Structure):
        _fields_ = [('size', W.DWORD), ('load', W.DWORD)] + [(n, ctypes.c_ulonglong) for n in ('totalPhys', 'availPhys', 'totalPage', 'availPage', 'totalVirtual', 'availVirtual', 'availExtended')]
    m = MEMORY(ctypes.sizeof(MEMORY))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    data['memory'] = {name: getattr(m, name) for name, _ in m._fields_}
    data['netRegistry'] = []
    for bits in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full', 0, winreg.KEY_READ | bits) as key:
            data['netRegistry'].append({n: winreg.QueryValueEx(key, n)[0] for n in ('Release', 'Version', 'Install', 'InstallPath')})
    data['wer'] = []
    base = Path('C:/ProgramData/Microsoft/Windows/WER/ReportArchive')
    for folder in sorted(base.glob('AppCrash_vs_setup_bootstr*'), key=lambda p: p.stat().st_mtime, reverse=True)[:6]:
        path = folder / 'Report.wer'
        if path.exists():
            raw = path.read_text(encoding='utf-16')
            lines = [s for s in raw.splitlines() if s.startswith(('EventType=', 'EventTime=', 'Sig[', 'DynamicSig[', 'AppName=', 'AppPath=', 'LoadedModule['))]
            data['wer'].append({'path': str(path), 'mtime': path.stat().st_mtime, 'fields': lines[:120]})
    paths = [root / 'vs_BuildTools.exe', Path('C:/Windows/System32/mscoree.dll'),
             Path('C:/Windows/Microsoft.NET/Framework/v4.0.30319/clr.dll'),
             Path('C:/Windows/Microsoft.NET/Framework64/v4.0.30319/clr.dll')]
    data['signatures'] = [signature(p) for p in paths]
    data['loads'] = []
    for path in ('C:/Windows/System32/mscoree.dll', 'C:/Windows/Microsoft.NET/Framework64/v4.0.30319/mscoreei.dll', 'C:/Windows/Microsoft.NET/Framework64/v4.0.30319/clr.dll'):
        source = 'import ctypes,json; p=' + repr(path) + '\ntry:\n d=ctypes.WinDLL(p,use_last_error=True); print(json.dumps({"path":p,"loaded":True}))\nexcept OSError as e:\n print(json.dumps({"path":p,"loaded":False,"winerror":e.winerror,"error":str(e)}))'
        try:
            p = subprocess.run([sys.executable, '-c', source], capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
            data['loads'].append({'exit': p.returncode, 'stdout': p.stdout.decode(errors='replace'), 'stderr': p.stderr.decode(errors='replace')})
        except subprocess.TimeoutExpired:
            data['loads'].append({'path': path, 'error': 'timeout'})
    print(json.dumps(data, indent=2))


#!/usr/bin/env python3
"""Trace only a disposable child loading .NET DLLs; never attach to other jobs.

Enables loader snaps in that child's memory only, not IFEO or global registry.
The Windows 10 x64 PEB offset is guarded against RtlGetNtGlobalFlags. The child
exits on completion and is terminated on the 25-second diagnostic deadline.
"""
import ctypes as C
from ctypes import wintypes as W
from collections import deque
import json
import os
import subprocess
import sys
import time

P = C.c_void_p
Z = C.c_size_t


class EXCEPTION_RECORD(C.Structure):
    _fields_ = [('code', W.DWORD), ('flags', W.DWORD), ('record', P), ('address', P),
                ('count', W.DWORD), ('information', Z * 15)]


class EXCEPTION(C.Structure):
    _fields_ = [('record', EXCEPTION_RECORD), ('firstChance', W.DWORD)]


class CREATE(C.Structure):
    _fields_ = [('file', W.HANDLE), ('process', W.HANDLE), ('thread', W.HANDLE),
                ('base', P), ('debugOffset', W.DWORD), ('debugSize', W.DWORD),
                ('threadLocal', P), ('start', P), ('imageName', P), ('unicode', W.WORD)]


class LOAD(C.Structure):
    _fields_ = [('file', W.HANDLE), ('base', P), ('debugOffset', W.DWORD),
                ('debugSize', W.DWORD), ('imageName', P), ('unicode', W.WORD)]


class STRING(C.Structure):
    _fields_ = [('address', P), ('unicode', W.WORD), ('length', W.WORD)]


class UNION(C.Union):
    _fields_ = [('exception', EXCEPTION), ('create', CREATE), ('load', LOAD),
                ('string', STRING), ('exit', W.DWORD)]


class EVENT(C.Structure):
    _fields_ = [('code', W.DWORD), ('pid', W.DWORD), ('tid', W.DWORD), ('u', UNION)]


CHILD = r'''
import ctypes as C, json, sys
from ctypes import wintypes as W
n=C.WinDLL('ntdll'); n.RtlGetCurrentPeb.restype=C.c_void_p; n.RtlGetNtGlobalFlags.restype=W.DWORD
assert C.sizeof(C.c_void_p)==8
p=n.RtlGetCurrentPeb(); flags=W.DWORD.from_address(p+0xbc)
assert flags.value==n.RtlGetNtGlobalFlags(), 'PEB offset validation failed'
flags.value |= 2
for dll in ('C:/Windows/Microsoft.NET/Framework64/v4.0.30319/mscoreei.dll', 'C:/Windows/Microsoft.NET/Framework64/v4.0.30319/clr.dll'):
 try:
  C.WinDLL(dll, use_last_error=True)
  print(json.dumps({'path':dll,'loaded':True}),flush=True)
 except OSError as e:
  print(json.dumps({'path':dll,'winerror':e.winerror,'error':str(e)}),flush=True)
'''


def trace(command, seconds=25, descendants=False):
    k = C.WinDLL('kernel32', use_last_error=True)
    k.WaitForDebugEvent.argtypes = [C.POINTER(EVENT), W.DWORD]
    k.ContinueDebugEvent.argtypes = [W.DWORD, W.DWORD, W.DWORD]
    k.ReadProcessMemory.argtypes = [W.HANDLE, P, P, Z, C.POINTER(Z)]
    k.WriteProcessMemory.argtypes = [W.HANDLE, P, P, Z, C.POINTER(Z)]
    k.GetFinalPathNameByHandleW.argtypes = [W.HANDLE, W.LPWSTR, W.DWORD, W.DWORD]
    k.CloseHandle.argtypes = [W.HANDLE]
    k.TerminateProcess.argtypes = [W.HANDLE, W.UINT]
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, creationflags=1 if descendants else 2)
    result = {'command': command, 'pid': child.pid, 'debugDescendants': descendants}
    events = deque(maxlen=8000)
    handles = {}
    handle = None
    def read(address, length):
        buf = C.create_string_buffer(min(length, 16000))
        actual = Z()
        if not k.ReadProcessMemory(handle, address, buf, len(buf), C.byref(actual)):
            return b''
        return buf.raw[:actual.value]
    def filename(handle):
        b = C.create_unicode_buffer(1024)
        if handle and k.GetFinalPathNameByHandleW(handle, b, len(b), 0):
            return b.value
        return None
    deadline = time.monotonic() + seconds
    finished = False
    try:
        while time.monotonic() < deadline:
            event = EVENT()
            if not k.WaitForDebugEvent(C.byref(event), 500):
                continue
            row = {'event': event.code, 'pid': event.pid}
            handle = handles.get(event.pid)
            status = 0x10002
            if event.code == 3:
                handle = event.u.create.process
                handles[event.pid] = handle
                row.update(path=filename(event.u.create.file), base=hex(event.u.create.base or 0))
                k.CloseHandle(event.u.create.file)
                # Enable before the loader caches NtGlobalFlag. Both PEB offsets
                # below are scoped to the observed Windows 10 x64 host only.
                class BASIC(C.Structure):
                    _fields_ = [('reserved', P), ('peb', P), ('reserved2', P * 2), ('pid', Z), ('parent', P)]
                n = C.WinDLL('ntdll')
                n.NtQueryInformationProcess.argtypes = [W.HANDLE, W.DWORD, P, W.DWORD, P]
                info = BASIC()
                rc = n.NtQueryInformationProcess(handle, 0, C.byref(info), C.sizeof(info), None)
                if rc:
                    raise OSError('NtQueryInformationProcess failed')
                flag_bytes = read(info.peb + 0xbc, 4)
                if len(flag_bytes) != 4:
                    raise OSError('Cannot read child NtGlobalFlag')
                flags = W.DWORD(int.from_bytes(flag_bytes, 'little') | 2)
                actual = Z()
                if not k.WriteProcessMemory(handle, info.peb + 0xbc, C.byref(flags), 4, C.byref(actual)) or actual.value != 4:
                    raise OSError('Cannot set child-only loader snaps')
                row['childOnlyLoaderSnaps'] = True
                wow_peb = P()
                rc = n.NtQueryInformationProcess(handle, 26, C.byref(wow_peb), C.sizeof(wow_peb), None)
                if rc:
                    raise OSError('Cannot query child WOW64 PEB')
                if wow_peb.value:
                    flag_bytes = read(wow_peb.value + 0x68, 4)
                    if len(flag_bytes) != 4:
                        raise OSError('Cannot read child WOW64 flags')
                    flags = W.DWORD(int.from_bytes(flag_bytes, 'little') | 2)
                    if not k.WriteProcessMemory(handle, wow_peb.value + 0x68, C.byref(flags), 4, C.byref(actual)):
                        raise OSError('Cannot set child WOW64 loader snaps')
                    row['wow64LoaderSnaps'] = True
            elif event.code == 6:
                row.update(path=filename(event.u.load.file), base=hex(event.u.load.base or 0))
                k.CloseHandle(event.u.load.file)
            elif event.code == 8:
                s = event.u.string
                row['text'] = read(s.address, s.length * (2 if s.unicode else 1)).decode('utf-16-le' if s.unicode else 'utf-8', errors='replace').rstrip('\x00')
            elif event.code == 1:
                e = event.u.exception
                row.update(code=hex(e.record.code), address=hex(e.record.address or 0), firstChance=e.firstChance)
                row['information'] = [hex(v) for v in e.record.information[:e.record.count]]
                if e.record.code not in (0x80000003, 0x4000001f):
                    status = 0x80010001
            elif event.code == 5:
                row['exit'] = event.u.exit
                handles.pop(event.pid, None)
                finished = not handles
            events.append(row)
            k.ContinueDebugEvent(event.pid, event.tid, status)
            if finished:
                break
    finally:
        if not finished:
            for h in handles.values():
                k.TerminateProcess(h, 1)
            result['deadlineExceeded'] = True
            # Drain termination events for this disposable child only.
            for _ in range(20):
                event = EVENT()
                if k.WaitForDebugEvent(C.byref(event), 100):
                    k.ContinueDebugEvent(event.pid, event.tid, 0x10002)
                    if event.code == 5:
                        break
        stdout, stderr = child.communicate(timeout=5)
        result.update(events=list(events), exit=child.returncode, stdout=stdout.decode(errors='replace'), stderr=stderr.decode(errors='replace'))
    return result



p=Path(r'C:\Users\VFL\AppData\Local\Temp\1a41243bb3148579e5ad14\vs_bootstrapper_d15\vs_setup_bootstrapper.exe')
sig=signature(p)
assert sig['winVerifyTrust']=='0x00000000',sig
print(json.dumps({'signature':sig,'trace':trace([str(p),'--help','--quiet','--norestart'])},indent=2))
