#!/usr/bin/env python3
"""Verify the archived bytes without opening private data or launching a job."""
import hashlib
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'handoff/MANIFEST.json').read_text())
errors = []
for record in manifest['files']:
    relative = Path(record['path'])
    if relative.is_absolute() or '..' in relative.parts:
        errors.append('Unsafe archive path')
        continue
    target = root / relative
    if 'symlink' in record:
        if not target.is_symlink() or os.readlink(target) != record['symlink']:
            errors.append(str(relative) + ': symlink mismatch')
    elif target.is_symlink() or not target.is_file():
        errors.append(str(relative) + ': missing regular file')
    elif target.stat().st_size != record['bytes'] or hashlib.sha256(target.read_bytes()).hexdigest() != record['sha256']:
        errors.append(str(relative) + ': byte/hash mismatch')
print(json.dumps({'files': len(manifest['files']), 'passed': not errors, 'errors': errors}, indent=2))
sys.exit(bool(errors))
