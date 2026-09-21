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


if __name__ == '__main__':
    main()
