#!/usr/bin/env python3
"""Trace only a disposable child loading .NET DLLs; never attach to other jobs.

Enables loader snaps in that child's memory only, not IFEO or global registry.
The Windows 10 x64 PEB offset is guarded against RtlGetNtGlobalFlags. The child
exits on completion and is terminated on the 25-second diagnostic deadline.
"""
import ctypes as C
from ctypes import wintypes as W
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


def trace(command, seconds=25):
    k = C.WinDLL('kernel32', use_last_error=True)
    k.WaitForDebugEvent.argtypes = [C.POINTER(EVENT), W.DWORD]
    k.ContinueDebugEvent.argtypes = [W.DWORD, W.DWORD, W.DWORD]
    k.ReadProcessMemory.argtypes = [W.HANDLE, P, P, Z, C.POINTER(Z)]
    k.WriteProcessMemory.argtypes = [W.HANDLE, P, P, Z, C.POINTER(Z)]
    k.GetFinalPathNameByHandleW.argtypes = [W.HANDLE, W.LPWSTR, W.DWORD, W.DWORD]
    k.CloseHandle.argtypes = [W.HANDLE]
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, creationflags=2)
    result = {'command': command, 'pid': child.pid, 'events': []}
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
            row = {'event': event.code}
            status = 0x10002
            if event.code == 3:
                handle = event.u.create.process
                row.update(path=filename(event.u.create.file), base=hex(event.u.create.base or 0))
                k.CloseHandle(event.u.create.file)
                # This helper creates only an x64 Python child. Enable before
                # the loader caches NtGlobalFlag, at CREATE_PROCESS, not later.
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
                finished = True
            if len(result['events']) < 2500:
                result['events'].append(row)
            k.ContinueDebugEvent(event.pid, event.tid, status)
            if finished:
                break
    finally:
        if not finished:
            child.kill()
            result['deadlineExceeded'] = True
            # Drain termination events for this disposable child only.
            for _ in range(20):
                event = EVENT()
                if k.WaitForDebugEvent(C.byref(event), 100):
                    k.ContinueDebugEvent(event.pid, event.tid, 0x10002)
                    if event.code == 5:
                        break
        stdout, stderr = child.communicate(timeout=5)
        result.update(exit=child.returncode, stdout=stdout.decode(errors='replace'), stderr=stderr.decode(errors='replace'))
    return result



print(json.dumps(trace([r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", "[System.Environment]::Version.ToString()"]),indent=2))
