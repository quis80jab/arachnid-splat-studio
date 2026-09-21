#!/usr/bin/env python3
"""Archive this handoff's source/evidence without recordings, weights or secrets.

This is an explicit local snapshot operation, not a runtime sync job. It never
deletes source files. Review MANIFEST.json and the repository diff before push.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request

REPO = Path(__file__).resolve().parents[1]
LIVE = Path('/Users/ben/work/splat-glass-mockup')
WORK = Path('/Users/ben/work')
NATIVE = Path('/Users/ben/dev/arachnid-lichtfeld')
FILES = []
OMITTED = []
SOURCE_SUFFIXES = {'.py', '.cpp', '.c', '.h', '.hpp', '.cu', '.cuh', '.m', '.mm',
                   '.swift', '.rs', '.slang', '.metal', '.glsl', '.comp', '.vert',
                   '.frag', '.sh', '.ps1', '.mjs', '.js', '.css', '.html', '.md',
                   '.patch', '.diff', '.cmake', '.in', '.cs', '.toml', '.yml', '.yaml'}
TEXT_SUFFIXES = {'.json', '.jsonl', '.txt', '.log', '.csv', '.spvasm', '.ptx'}
SKIP_DIRS = {'.git', '__pycache__', 'node_modules', '.venv', '.venv312', '.venv39',
             'cache', 'build', 'target', 'cargo-home', 'module-cache', 'repaired',
             'source', 'snapshot', '.pytest_cache'}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def put(src, dst):
    """Copy bytes, preserving executable mode and relative test symlinks."""
    if any(x.startswith('.env') or x in {'credentials', 'secrets'} for x in src.parts):
        raise RuntimeError('Refusing sensitive path: ' + str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        target = os.readlink(src)
        if Path(target).is_absolute() or '..' in Path(target).parts:
            OMITTED.append({'source': str(src), 'reason': 'external symlink', 'target': target})
            return
        if dst.is_symlink():
            if os.readlink(dst) != target:
                raise RuntimeError('Different destination symlink: ' + str(dst))
        elif dst.exists():
            raise RuntimeError('Destination is not a symlink: ' + str(dst))
        else:
            dst.symlink_to(target)
        record = {'source': str(src), 'path': str(dst.relative_to(REPO)), 'symlink': target}
    else:
        if dst.is_symlink():
            raise RuntimeError('Refusing to follow destination symlink')
        if dst.exists():
            if digest(src) != digest(dst):
                raise RuntimeError('Archived file changed; review before replacing: ' + str(dst))
        else:
            shutil.copy2(src, dst)
        record = {'source': str(src), 'path': str(dst.relative_to(REPO)),
                  'bytes': src.stat().st_size, 'sha256': digest(src)}
        if digest(dst) != record['sha256']:
            raise RuntimeError('Copy hash mismatch: ' + str(dst))
    FILES.append(record)


def walk_selected(root, destination, assets=False, binary_fixtures=False):
    for current, dirs, names in os.walk(root, followlinks=False):
        kept = []
        for name in sorted(dirs):
            p = Path(current) / name
            if name in SKIP_DIRS or name.endswith('.dSYM') or p.is_symlink():
                OMITTED.append({'source': str(p), 'reason': 'dependency/cache/build directory or symlink'})
            else:
                kept.append(name)
        dirs[:] = kept
        for name in sorted(names):
            p = Path(current) / name
            size = p.stat().st_size if p.is_file() else 0
            include = p.suffix in SOURCE_SUFFIXES or name in {'CMakeLists.txt', 'LICENSE', 'OFL.txt', 'PINNED_COMMIT', 'SOURCE_COMMIT.txt', 'FILES.sha256', 'SHA256SUMS.txt'}
            include = include or (p.suffix in TEXT_SUFFIXES and size <= 512 * 1024)
            include = include or (assets and p.suffix in {'.ttf', '.woff2', '.svg'})
            include = include or (binary_fixtures and p.suffix == '.bin' and 'fixture' in name and size < 32 * 1024 * 1024)
            include = include or (binary_fixtures and p.suffix == '.json' and name.startswith('fixtures') and size < 32 * 1024 * 1024)
            if include and (p.is_file() or p.is_symlink()):
                put(p, destination / p.relative_to(root))
            else:
                OMITTED.append({'source': str(p), 'reason': 'generated payload, media, binary or non-source asset', 'bytes': size})


def main():
    # Runtime source and browser dependencies; no recording or workspace state.
    for p in sorted(LIVE.iterdir()):
        if p.is_file() and p.suffix in {'.js', '.mjs', '.css', '.html', '.md', '.json'}:
            put(p, REPO / 'glass' / p.name)
    for name in ['fonts', 'reader', 'profiles', 'reused', 'vendor', 'tests', 'tools', 'backups', 'research']:
        walk_selected(LIVE / name, REPO / 'glass' / name, assets=True)
    for name in ['flight.mcap', 'saved-run', 'workspace', 'node_modules']:
        OMITTED.append({'source': str(LIVE / name), 'reason': 'local recording/runtime data/dependency; preserved in place'})

    # Existing test/build logs are observations, not newly rerun acceptance.
    for p in sorted((LIVE / 'workspace').iterdir()):
        if p.is_file() and p.suffix in {'.log', '.md', '.json'} and p.name.startswith(('apple-', 'ui-', 'drive-', 'v2.1-', 'model-', 'segformer-', 'pro-workspace-', 'workspace-state')) and p.stat().st_size < 512 * 1024:
            put(p, REPO / 'handoff/evidence/studio' / p.name)
    build_evidence = WORK / 'lichtfeld-local-build/training-evidence'
    for p in sorted(build_evidence.iterdir()):
        if p.is_file() and p.suffix in SOURCE_SUFFIXES | TEXT_SUFFIXES and p.stat().st_size < 512 * 1024:
            put(p, REPO / 'handoff/evidence/native' / p.name)
    for name in ['cuda-mask-reference', 'cuda-masked-photometric-reference', 'windows-dll-debug']:
        walk_selected(build_evidence / name, REPO / 'handoff/evidence/native' / name, binary_fixtures=True)

    # Preserve every authored staging source, modest diagnostics, and original
    # fixture binaries. Large captured arrays remain local with their manifests.
    for root in sorted(WORK.glob('lichtfeld-*-staging')):
        if root.name == 'lichtfeld-masked-cli-staging':
            manifest = root / 'FINAL-SAFE-COMMIT-MANIFEST-20260921.json'
            for rel, expected in json.loads(manifest.read_text())['files'].items():
                source = root / rel
                if expected['kind'] == 'regular' and digest(source) != expected['sha256']:
                    raise RuntimeError('Worker delivery changed: ' + str(source))
                put(source, REPO / 'handoff/agents' / root.name / rel)
            put(manifest, REPO / 'handoff/agents' / root.name / manifest.name)
        else:
            walk_selected(root, REPO / 'handoff/agents' / root.name, binary_fixtures=True)

    # Use the app's own credential/path-stripping share export, read-only.
    def read_json(route):
        with urllib.request.urlopen('http://127.0.0.1:8798' + route, timeout=15) as response:
            return json.load(response)
    workspace_records = read_json('/api/workspaces')['workspaces']
    for record in workspace_records:
        shared = read_json('/api/workspaces/' + record['id'] + '/share')
        dst = REPO / 'handoff/workspaces' / (record['id'] + '.json')
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(shared, indent=2) + '\n')
        FILES.append({'source': 'read-only local /api/workspaces/' + record['id'] + '/share',
                      'path': str(dst.relative_to(REPO)), 'bytes': dst.stat().st_size, 'sha256': digest(dst)})

    out = {'schema': 1, 'snapshot_date': '2026-09-21', 'live_source': str(LIVE),
           'policy': 'Source, checked-in browser dependencies, diagnostic evidence and synthetic fixtures. No raw capture, model weight, credential, dependency cache or compiled application.',
           'files': FILES, 'omitted_preserved_locally': OMITTED}
    (REPO / 'handoff/MANIFEST.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'files': len(FILES), 'bytes': sum(x.get('bytes', 0) for x in FILES), 'omissions': len(OMITTED), 'workspaces': len(workspace_records)}))


if __name__ == '__main__':
    main()
