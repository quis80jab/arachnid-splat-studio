"""Split a file into sha256-verified parts for a resumable fetch-back over a flaky link.

Runs on scanstation2 (cmd.exe has no way to split a file; PowerShell is broken there):

    python -B nn_chunks.py split <file> <parts-dir> <chunk-bytes>

writes <parts-dir>/p00000, p00001, ... and prints one line

    __MANIFEST__{"size":N,"sha256":"...","chunkBytes":N,"chunks":[{"index","name","offset","length","sha256"}]}

The Studio fetches each part with retries, verifies it, reassembles and verifies the whole file
(glass/remote-staging.mjs). Idempotent: an existing part with the right bytes is left alone.
"""
import hashlib
import json
import os
import sys


def part_name(index):
    return 'p%05d' % index


def split(path, parts_dir, chunk_bytes):
    if chunk_bytes <= 0:
        raise ValueError('chunk size must be positive')
    os.makedirs(parts_dir, exist_ok=True)
    whole = hashlib.sha256()
    chunks = []
    size = os.path.getsize(path)
    with open(path, 'rb') as source:
        index = 0
        offset = 0
        while offset < size:
            data = source.read(chunk_bytes)
            if not data:
                break
            whole.update(data)
            digest = hashlib.sha256(data).hexdigest()
            name = part_name(index)
            target = os.path.join(parts_dir, name)
            existing = None
            if os.path.exists(target) and os.path.getsize(target) == len(data):
                with open(target, 'rb') as handle:
                    existing = hashlib.sha256(handle.read()).hexdigest()
            if existing != digest:
                tmp = target + '.tmp'
                with open(tmp, 'wb') as handle:
                    handle.write(data)
                os.replace(tmp, target)
            chunks.append({'index': index, 'name': name, 'offset': offset, 'length': len(data), 'sha256': digest})
            offset += len(data)
            index += 1
    # Stale parts from an earlier, longer file would never be fetched, but remove them anyway.
    keep = {c['name'] for c in chunks}
    for entry in os.listdir(parts_dir):
        if entry.startswith('p') and entry not in keep:
            try:
                os.remove(os.path.join(parts_dir, entry))
            except OSError:
                pass
    return {'size': size, 'sha256': whole.hexdigest(), 'chunkBytes': chunk_bytes, 'chunks': chunks}


def main(argv):
    if len(argv) != 5 or argv[1] != 'split':
        sys.stderr.write('usage: nn_chunks.py split <file> <parts-dir> <chunk-bytes>\n')
        return 2
    manifest = split(argv[2], argv[3], int(argv[4]))
    sys.stdout.write('__MANIFEST__' + json.dumps(manifest, separators=(',', ':')) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
