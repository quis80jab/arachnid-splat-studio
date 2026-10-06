"""nn_chunks.split: parts, manifest and idempotent re-split."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_chunks


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_split_parts_and_manifest(self):
        data = os.urandom(2500)
        source = self.root / 'out.tar'
        source.write_bytes(data)
        manifest = nn_chunks.split(str(source), str(self.root / 'parts'), 1000)
        self.assertEqual(manifest['size'], 2500)
        self.assertEqual(manifest['sha256'], hashlib.sha256(data).hexdigest())
        self.assertEqual([c['length'] for c in manifest['chunks']], [1000, 1000, 500])
        self.assertEqual([c['name'] for c in manifest['chunks']], ['p00000', 'p00001', 'p00002'])
        joined = b''.join((self.root / 'parts' / c['name']).read_bytes() for c in manifest['chunks'])
        self.assertEqual(joined, data)
        for c in manifest['chunks']:
            self.assertEqual(c['sha256'], hashlib.sha256(data[c['offset']:c['offset'] + c['length']]).hexdigest())

    def test_resplit_repairs_corrupt_part_and_drops_stale(self):
        data = os.urandom(3000)
        source = self.root / 'f'
        source.write_bytes(data)
        parts = self.root / 'parts'
        nn_chunks.split(str(source), str(parts), 1000)
        (parts / 'p00001').write_bytes(b'corrupt')
        (parts / 'p00009').write_bytes(b'stale')
        manifest = nn_chunks.split(str(source), str(parts), 1000)
        self.assertEqual((parts / 'p00001').read_bytes(), data[1000:2000])
        self.assertFalse((parts / 'p00009').exists())
        self.assertEqual(len(manifest['chunks']), 3)

    def test_empty_file_and_cli(self):
        source = self.root / 'empty'
        source.write_bytes(b'')
        self.assertEqual(nn_chunks.split(str(source), str(self.root / 'p'), 10)['chunks'], [])
        out = subprocess.run([sys.executable, '-B', str(Path(nn_chunks.__file__)), 'split', str(source), str(self.root / 'p2'), '10'],
                             capture_output=True, text=True, check=True).stdout
        self.assertTrue(out.startswith('__MANIFEST__'))
        self.assertEqual(json.loads(out[len('__MANIFEST__'):])['size'], 0)
        with self.assertRaises(ValueError):
            nn_chunks.split(str(source), str(self.root / 'p3'), 0)


if __name__ == '__main__':
    unittest.main()
