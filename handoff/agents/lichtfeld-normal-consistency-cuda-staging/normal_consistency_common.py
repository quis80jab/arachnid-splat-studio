"""Local byte/provenance helpers; importing this module never contacts a device."""
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parent
PIN = '02f40876803a2cfb78c9602be2dc05a4e433280f'
GUARDS = [0x4b123456, 0xcb765432, 0xdeadbeef, 0x13579bdf]
CANARY = 0x41f80000
TAIL = 8
NO_BASELINE = 0xffffffff
META = ('height', 'width', 'weighted', 'fx_bits', 'fy_bits', 'cx_bits', 'cy_bits',
        'weight_bits', 'dtype', 'route', 'applications', 'frozen_from_index',
        'isolate_center', 'groups', 'kernel_executed', 'wrapper_skip',
        'stats_authority', 'finals_authority', 'gradient_authority', 'loss_authority')
ARRAYS = ('normal_bits', 'depth_bits', 'alpha_bits', 'roi_bits',
          'seed_normal_bits', 'seed_depth_bits', 'seed_alpha_bits',
          'stats_partial_words', 'finals_bits', 'loss_partial_words',
          'first_grad_normal_bits', 'first_grad_depth_bits', 'first_grad_alpha_bits',
          'grad_normal_bits', 'grad_depth_bits', 'grad_alpha_bits', 'loss_bits')
POLICY = {
    'scope': 'Predeclared independent CPU sanity, using the existing native DepthConsistency component tolerances unchanged; not a claim of Apple comparison.',
    'loss_bits': [3e-6, 1e-4], 'finals_bits': [4e-6, 1e-5],
    'grad_normal_bits': [3e-7, 6e-5], 'grad_depth_bits': [5e-7, 1e-4],
    'grad_alpha_bits': [1e-6, 1e-4], 'double_partial_words': [1e-12, 3e-6],
    'finite_difference': [3e-9, 3e-5],
    'formula': 'abs(actual-reference) <= atol + rtol*abs(reference), finite values only. All nonfinite comparisons are observations, never finite passes.',
    'raw': 'Retain every differing rounded bit and every outside-policy observation. No diagnostic-case or cancellation waiver.',
    'repeat': 'Record both actual workloads and all differing output words. Atomic additions may differ; equality is measured, never required or fabricated.',
    'reference': 'Independent Decimal precision50 geometry/objective and scatter adjoints. Float32 gate/weight materialization is explicit. Not an emulator for CUDA FMA/approximate division/sqrt/atomic order.',
    'numeric_policy_changes_after_capture': 'Forbidden.',
}
SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=5',
               '-o', 'ConnectionAttempts=1', '-o', 'UpdateHostKeys=no', '-o', 'ControlMaster=no',
               '-o', 'ControlPath=none', '-o', 'ForwardAgent=no', '-o', 'ClearAllForwardings=yes',
               '-o', 'PermitLocalCommand=no']


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def f32(value):
    try:
        return struct.unpack('<f', struct.pack('<f', value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def bits(value):
    return struct.unpack('<I', struct.pack('<f', f32(value)))[0]


def value(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def words_bytes(words):
    return struct.pack('<' + 'I' * len(words), *words)


def double_words(x):
    return list(struct.unpack('<II', struct.pack('<d', x)))


def double_value(words):
    return struct.unpack('<d', words_bytes(words))[0]


def fnv64(data):
    result = 14695981039346656037
    for byte in data:
        result = ((result ^ byte) * 1099511628211) & 0xffffffffffffffff
    return result


def function_source(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(text, node) + '\n'


def excerpt(text, token, start=None, semicolon=False):
    # Retain byte offsets while removing braces/tokens in comments and literals.
    code = re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda m: ''.join('\n' if c == '\n' else ' ' for c in m[0]), text)
    where = code.index(token)
    first = code.rfind(start, 0, where) if start else code.rfind('\n', 0, where) + 1
    if first < 0:
        raise ValueError('Missing excerpt start: ' + token)
    end = code.index('{', where) + 1
    depth = 1
    while depth:
        depth += (code[end] == '{') - (code[end] == '}')
        end += 1
    if semicolon:
        if text[end] != ';':
            raise ValueError('Missing source semicolon')
        end += 1
    return text[first:end], text[:first].count('\n') + 1, text[:end].count('\n') + 1


def verify_sources():
    inventory = json.loads((ROOT / 'sources/inventory.json').read_text())
    if inventory['pin'] != PIN:
        raise ValueError('Unexpected source pin')
    for rec in inventory['files']:
        data = (ROOT / rec['snapshot']).read_bytes()
        blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if sha(data) != rec['sha256'] or blob != rec['git_blob']:
            raise ValueError('Source drift: ' + rec['path'])
    for rec in json.loads((ROOT / 'reviewed/inventory.json').read_text()):
        if sha((ROOT / rec['snapshot']).read_bytes()) != rec['sha256']:
            raise ValueError('Reviewed scaffold drift: ' + rec['snapshot'])
    return inventory


def manifest(folder):
    data = {'files': {str(p.relative_to(folder)): sha(p.read_bytes()) for p in sorted(folder.rglob('*'))
                      if p.is_file() and p.name != 'manifest.json'}}
    (folder / 'manifest.json').write_bytes(canonical(data) + b'\n')
    return data


def verify_manifest(folder):
    data = json.loads((folder / 'manifest.json').read_text())
    for name, digest in data['files'].items():
        if sha((folder / name).read_bytes()) != digest:
            raise ValueError('Immutable manifest mismatch: ' + str(folder / name))
    return data
