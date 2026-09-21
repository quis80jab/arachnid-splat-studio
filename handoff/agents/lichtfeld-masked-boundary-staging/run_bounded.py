#!/usr/bin/env python3
"""Owned, bounded execution of boundary_diagnostic with provenance capture.

Limits: one child, its own process group, 12 s wall, Session budget 256 MiB,
report < 1 MiB. Records SHA-256 of the executable, the static libraries it was
linked against, every consumed input file, and the report. Kills the whole
group on timeout. No retry.
"""
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path('/Users/ben/work/lichtfeld-local-build/training')
INPUTS = Path('/Users/ben/work/lichtfeld-masked-cli-staging/integration-verification-v1/prepared/20260921T060504084846Z-67955765/inputs')
BINARY = HERE / 'boundary_diagnostic'
WALL = 12.0
REPORT_LIMIT = 1024 * 1024


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = HERE / 'evidence-v1'
    out.mkdir(exist_ok=False)
    report = out / 'report.json'
    inputs = {}
    for rel in ('seed.ply', 'gpu-none-float32/dataset.json', 'gpu-none-float32/0.rgb32', 'gpu-none-float32/0.roi',
                'gpu-zero-alpha/0.rgb32', 'gpu-zero-alpha/0.roi', 'gpu-zero-alpha/0.mask',
                'gpu-zero-opacity/0.rgb32', 'gpu-zero-opacity/0.roi', 'gpu-zero-opacity/0.mask'):
        p = INPUTS / rel
        inputs[rel] = dict(bytes=p.stat().st_size, sha256=sha(p))
    libs = {str(p.relative_to(BUILD)): sha(p) for p in (BUILD / 'liblfs_vulkan_training.a', BUILD / 'liblfs_mac_preview_host.a', BUILD / 'liblfs_mac_preview_camera.a',
                                                         BUILD / 'liblfs_core.a', BUILD / 'liblfs_diagnostics.a', BUILD / 'src/rendering/rasterizer/vulkan/liblfs_vulkan_rasterizer.a')}
    argv = [str(BINARY), '--inputs', str(INPUTS), '--report', str(report), '--budget-mib', '256']
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, cwd=str(HERE))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=WALL)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(child.pid, signal.SIGKILL)
        stdout, stderr = child.communicate()
    elapsed = time.time() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    record = dict(schema='apple-masked-boundary-run-v1', argv=argv, exit_code=child.returncode, timed_out=timed_out,
                  wall_seconds=elapsed, wall_limit_seconds=WALL, child_max_rss_bytes=after.ru_maxrss,
                  stdout=stdout.decode(errors='replace')[-4096:], stderr=stderr.decode(errors='replace')[-4096:],
                  binary=dict(path=str(BINARY), bytes=BINARY.stat().st_size, sha256=sha(BINARY)),
                  source_sha256=sha(HERE / 'boundary_diagnostic.cpp'), linked_static_libraries=libs,
                  build_identity_header=(BUILD / 'build_identity.hpp').read_text().strip(), inputs=inputs,
                  report=dict(path=str(report), exists=report.exists(), bytes=report.stat().st_size if report.exists() else 0,
                              sha256=sha(report) if report.exists() else None, within_limit=report.exists() and report.stat().st_size <= REPORT_LIMIT))
    (out / 'run.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k, v in record.items() if k not in ('stdout', 'stderr', 'inputs', 'linked_static_libraries')}, indent=2))
    print(record['stdout'][-600:])
    print(record['stderr'][-600:])
    sys.exit(0 if child.returncode == 0 and not timed_out else 1)


if __name__ == '__main__':
    main()
