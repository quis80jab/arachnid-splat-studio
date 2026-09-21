#!/usr/bin/env python3
"""Bounded, read-only Windows DLL/setup diagnostics; no environment/credential dump."""
import ctypes
from ctypes import wintypes as W
import datetime
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


def run(command, timeout=12):
    try:
        p = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL,
                           timeout=timeout)
        def decode(b):
            return b.decode('utf-16' if b.startswith(b'\xff\xfe') else 'utf-8', errors='replace').replace('\x00', '')
        return {'command': command, 'exit': p.returncode,
                'stdout': decode(p.stdout)[-40000:], 'stderr': decode(p.stderr)[-4000:]}
    except subprocess.TimeoutExpired:
        return {'command': command, 'error': 'timeout', 'timeoutSeconds': timeout}
    except OSError as e:
        return {'command': command, 'error': str(e)}


def context():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    u = ctypes.WinDLL('user32', use_last_error=True)
    k.GetCurrentThreadId.restype = W.DWORD
    u.GetProcessWindowStation.restype = W.HANDLE
    u.GetThreadDesktop.argtypes = [W.DWORD]
    u.GetThreadDesktop.restype = W.HANDLE
    u.GetUserObjectInformationW.argtypes = [W.HANDLE, ctypes.c_int, W.LPVOID, W.DWORD, ctypes.POINTER(W.DWORD)]
    def name(handle):
        buf = ctypes.create_unicode_buffer(256)
        size = W.DWORD()
        if u.GetUserObjectInformationW(handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(size)):
            return buf.value
        return {'error': ctypes.get_last_error()}
    session = W.DWORD()
    k.ProcessIdToSessionId(os.getpid(), ctypes.byref(session))
    return {'pid': os.getpid(), 'parentPid': os.getppid(), 'sessionId': session.value,
            'windowStation': name(u.GetProcessWindowStation()),
            'desktop': name(u.GetThreadDesktop(k.GetCurrentThreadId())),
            'admin': bool(ctypes.windll.shell32.IsUserAnAdmin()),
            'pythonBits': struct.calcsize('P') * 8, 'python': sys.executable}


def pe_info(path):
    b = Path(path).read_bytes()
    off = struct.unpack_from('<I', b, 0x3c)[0]
    if b[:2] != b'MZ' or b[off:off+4] != b'PE\0\0':
        raise ValueError('Not a PE image')
    machine, count = struct.unpack_from('<HH', b, off + 4)
    optional_size = struct.unpack_from('<H', b, off + 20)[0]
    optional = off + 24
    magic = struct.unpack_from('<H', b, optional)[0]
    directories = optional + (112 if magic == 0x20b else 96)
    imports_rva = struct.unpack_from('<I', b, directories + 8)[0]
    sections = []
    for i in range(count):
        s = optional + optional_size + i * 40
        virtual_size, rva, size, pointer = struct.unpack_from('<IIII', b, s + 8)
        sections.append((rva, max(size, virtual_size), pointer))
    def fileoff(rva):
        for start, size, pointer in sections:
            if start <= rva < start + size:
                return pointer + rva - start
        raise ValueError('Unmapped RVA')
    imports = []
    if imports_rva:
        cursor = fileoff(imports_rva)
        for _ in range(256):
            row = struct.unpack_from('<IIIII', b, cursor)
            if not any(row):
                break
            start = fileoff(row[3])
            imports.append(b[start:b.index(0, start)].decode('ascii'))
            cursor += 20
    return {'path': str(path), 'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest(),
            'machine': hex(machine), 'imports': imports}


def main():
    if os.name != 'nt':
        raise SystemExit('Windows only')
    root = Path.home() / 'work/lichtfeld-parity-toolchain'
    data = {'capturedAt': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'context': context()}
    data['bootstrapper'] = pe_info(root / 'vs_BuildTools.exe')
    data['installLockExists'] = (root / 'msvc-install.lock').exists()
    data['commands'] = [
        run(['query', 'session']),
        run(['tasklist', '/fo', 'csv', '/nh']),
        run(['wevtutil', 'qe', 'Application', '/q:*[System[TimeCreated[timediff(@SystemTime) <= 7200000] and (Level=1 or Level=2 or Level=3)]]', '/c:25', '/rd:true', '/f:xml']),
        run([r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive', '-Command', '[System.Environment]::Version.ToString()']),
    ]
    data['runtimeFiles'] = []
    for framework in ('Framework', 'Framework64'):
        for dll in ('clr.dll', 'mscoreei.dll', 'mscorlib.dll', 'mscorwks.dll'):
            path = Path('C:/Windows/Microsoft.NET') / framework / 'v4.0.30319' / dll
            data['runtimeFiles'].append({'path': str(path), 'exists': path.exists(), 'bytes': path.stat().st_size if path.exists() else None})
    # Only report setup-related WER filenames, never arbitrary app report data.
    data['werReports'] = []
    for base in (Path('C:/ProgramData/Microsoft/Windows/WER'), Path.home() / 'AppData/Local/Microsoft/Windows/WER'):
        if base.exists():
            for folder in ('ReportArchive', 'ReportQueue'):
                p = base / folder
                if p.exists():
                    for child in p.iterdir():
                        if any(s in child.name.lower() for s in ('vs_build', 'powershell', 'vs_setup', 'setup.exe')):
                            data['werReports'].append(str(child))
    print(json.dumps(data, indent=2))



paths=['C:/Windows/Microsoft.NET/Framework64/v4.0.30319/mscoreei.dll','C:/Windows/Microsoft.NET/Framework/v4.0.30319/clr.dll','C:/Windows/System32/ucrtbase_clr0400.dll']
data={'files':[]}
for path in paths:
 b=Path(path).read_bytes(); off=struct.unpack_from('<I',b,0x3c)[0]; count=struct.unpack_from('<H',b,off+6)[0]; opt=struct.unpack_from('<H',b,off+20)[0]
 rows=[]
 for i in range(count):
  s=off+24+opt+i*40; name=b[s:s+8].rstrip(b'\x00').decode(errors='replace'); vs,rva,size,ptr=struct.unpack_from('<IIII',b,s+8)
  chunk=b[ptr:ptr+size]; rows.append({'name':name,'size':size,'zeroFraction':round(chunk.count(0)/max(1,len(chunk)),4)})
 data['files'].append({'pe':pe_info(path),'sections':rows,'hardlinks':run(['fsutil','hardlink','list',path]),'verify':run(['sfc','/verifyfile='+path.replace('/','\\')],timeout=25)})
print(json.dumps(data,indent=2))
