#!/usr/bin/env python3
"""Run a native component comparison once, retaining a fresh bounded report.

This harness does not decide numerical acceptance or retry a failed comparison.
The native comparator owns those decisions and must create its --report output.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time


def terminate(child):
    if child is None:
        return
    # The child is the leader of a new group; never target an unrelated group.
    for sig, grace in ((signal.SIGTERM, .25), (signal.SIGKILL, .25)):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
    child.wait()


def run(args):
    root = Path(args.reports_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=args.name + '-', dir=root))
    report, log = folder / 'comparison.jsonl', folder / 'process.log'
    record = {'schema': 'mac-comparison-attempt-v1', 'name': args.name,
              'report': str(report), 'log': str(log), 'completed': False,
              'childExitCode': None, 'accepted': False, 'noRetry': True}
    started = time.monotonic()
    child = None
    failure = None

    def interrupted(signum, _frame):
        raise InterruptedError(f'Received signal {signum}')

    previous = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with log.open('xb') as output:
            child = subprocess.Popen([*args.command, '--report', str(report)],
                                     stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            while True:
                code = child.poll()
                if time.monotonic() - started > args.timeout:
                    raise RuntimeError('Comparison exceeded time limit')
                if log.stat().st_size > args.log_limit:
                    raise RuntimeError('Comparison exceeded log limit')
                if report.exists() and report.stat().st_size > args.report_limit:
                    raise RuntimeError('Comparison exceeded report limit')
                if code is not None:
                    break
                time.sleep(.025)
        record['childExitCode'] = child.wait()
        s = report.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_size == 0:
            raise RuntimeError('Comparator did not create a nonempty regular report')
        record['reportBytes'] = s.st_size
        record['reportSha256'] = hashlib.sha256(report.read_bytes()).hexdigest()
        record['completed'] = True
        record['accepted'] = code == 0
        return_code = code if code >= 0 else 128 - code
    except (Exception, KeyboardInterrupt) as error:
        failure = str(error) or type(error).__name__
        record['error'] = failure
        return_code = 2
    finally:
        # Ignore further termination signals until the owned group is reaped
        # and its evidence is saved. Signals are restored before returning.
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        terminate(child)
        if child is not None:
            record['childExitCode'] = child.returncode
        record['elapsedSeconds'] = time.monotonic() - started
        record['ownedChildReaped'] = child is None or child.poll() is not None
        with (folder / 'attempt.json').open('x') as output:
            json.dump(record, output, indent=2, allow_nan=False)
            output.write('\n')
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if log.exists():
        # Keep console output small; all native output stays in process.log.
        with log.open('rb') as source:
            source.seek(max(0, log.stat().st_size - 8192))
            sys.stdout.write(source.read(8192).decode('utf-8', errors='replace'))
    print(f'Comparison evidence: {folder}', flush=True)
    if failure:
        print(f'Comparison refused: {failure}', file=sys.stderr)
    return return_code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports-dir', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--report-limit', type=int, default=32 * 1024 * 1024)
    p.add_argument('--log-limit', type=int, default=1024 * 1024)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.command[:1] == ['--']:
        args.command.pop(0)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}', args.name):
        p.error('Invalid comparison name')
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 300:
        p.error('Timeout must be finite and within (0, 300] seconds')
    if not 0 < args.report_limit <= 32 * 1024 * 1024 or not 0 < args.log_limit <= 1024 * 1024:
        p.error('Invalid output limits')
    if not args.command or not Path(args.command[0]).is_absolute() or '--report' in args.command:
        p.error('Use an absolute comparator command without --report')
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
