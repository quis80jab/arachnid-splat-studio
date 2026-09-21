#!/usr/bin/env python3
"""Install the reference C++ compiler on Windows; opt-in, no reboot or driver.

Run locally on the chosen Windows development host with --install-msvc.
The coordinator must authenticate that host before transferring this script.
Only the official VS 2022 bootstrapper is downloaded. CUDA and other tools are
separate steps: this command does not claim a usable reference build.
"""
import argparse
import ctypes
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

VS_URL = 'https://aka.ms/vs/17/release/vs_BuildTools.exe'
COMPONENTS = (
    'Microsoft.VisualStudio.Component.VC.14.39.17.9.x86.x64',
    'Microsoft.VisualStudio.Component.Windows11SDK.22621',
    'Microsoft.VisualStudio.Component.VC.CMake.Project',
)


def installer_args(exe, install_root):
    args = [str(exe), '--quiet', '--wait', '--norestart', '--nocache',
            '--installPath', str(install_root), '--addProductLang', 'en-US']
    for component in COMPONENTS:
        args += ['--add', component]
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=Path.home() / 'work/lichtfeld-parity-toolchain')
    parser.add_argument('--install-msvc', action='store_true')
    args = parser.parse_args()
    if os.name != 'nt' or not args.install_msvc:
        parser.error('Explicit --install-msvc on the authenticated Windows host required')
    if not ctypes.windll.shell32.IsUserAnAdmin():
        parser.error('An already elevated session is required; no elevation or reboot attempted')
    if shutil.disk_usage(Path.home()).free < 25 * 1024**3:
        parser.error('Need at least 25 GiB free before installing the reference tools')
    args.root.mkdir(parents=True, exist_ok=True)
    # Keep the exclusive-created lock file for the worker lifetime. Stale locks
    # need explicit inspection rather than automatically starting another install.
    lock = args.root / 'msvc-install.lock'
    try:
        lock_fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        parser.error('Install lock exists; inspect its PID/status before retrying')
    os.write(lock_fd, str(os.getpid()).encode())
    os.close(lock_fd)
    status = {'workerPid': os.getpid(), 'startedAt': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'source': VS_URL, 'components': list(COMPONENTS),
              'installRoot': str(args.root / 'vs2022'), 'status': 'starting'}
    def publish(**values):
        status.update(values)
        temp = args.root / 'msvc-status.json.tmp'
        temp.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
        temp.replace(args.root / 'msvc-status.json')
        print(json.dumps(values), flush=True)
    try:
        vcvars = args.root / 'vs2022/VC/Auxiliary/Build/vcvars64.bat'
        compilers = list((args.root / 'vs2022/VC/Tools/MSVC').glob('14.39.*/bin/Hostx64/x64/cl.exe'))
        if vcvars.is_file() and compilers:
            publish(status='already-installed', compilers=[str(p) for p in compilers])
            return
        exe = args.root / 'vs_BuildTools.exe'
        publish(status='downloading')
        # Do not reuse a stale arbitrary executable: fetch from the official
        # HTTPS endpoint and retain its final URL and digest for provenance.
        with urllib.request.urlopen(VS_URL, timeout=60) as response:
            final = urllib.parse.urlparse(response.url)
            if final.scheme != 'https' or not (
                final.hostname == 'download.visualstudio.microsoft.com'
                or final.hostname == 'download.microsoft.com'
            ):
                raise RuntimeError('Unexpected Microsoft bootstrapper redirect')
            part = exe.with_suffix('.part')
            size = 0
            with part.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > 64 * 1024**2:
                        raise RuntimeError('Bootstrapper exceeds the 64 MiB bound')
                    output.write(chunk)
            if part.read_bytes()[:2] != b'MZ':
                raise RuntimeError('Bootstrapper is not a Windows executable')
            part.replace(exe)
        command = installer_args(exe, args.root / 'vs2022')
        publish(status='installing', bootstrapperBytes=size, finalUrl=response.url,
                bootstrapperSha256=hashlib.sha256(exe.read_bytes()).hexdigest(), command=command)
        with (args.root / 'msvc-installer.log').open('ab', buffering=0) as output:
            child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL)
            publish(installerPid=child.pid)
            code = child.wait()
        compilers = list((args.root / 'vs2022/VC/Tools/MSVC').glob('14.39.*/bin/Hostx64/x64/cl.exe'))
        publish(exitCode=code, compilers=[str(p) for p in compilers], vcvars=vcvars.is_file())
        if code == 3010:
            publish(status='restart-required', detail='No restart performed')
        elif code == 0 and compilers and vcvars.is_file():
            publish(status='installed-unverified')
        else:
            publish(status='failed', detail='Installer exit/artifact verification failed')
            raise SystemExit(1)
    except Exception as exc:
        publish(status='failed', error=type(exc).__name__, detail=str(exc)[:1000])
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
