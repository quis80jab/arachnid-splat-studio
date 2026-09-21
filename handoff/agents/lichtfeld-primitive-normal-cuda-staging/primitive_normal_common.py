"""Offline bytes, bounds and immutable provenance; no device or network on import."""
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import os
import stat
from primitive_normal_windows_file import read_windows_regular

ROOT=Path(__file__).resolve().parent
PIN='02f40876803a2cfb78c9602be2dc05a4e433280f'
META=('n','mode','applications','native_forward_refusal','native_backward_refusal','groups','forward_authority','backward_authority','accumulation_authority')
INPUTS=('scales_bits','quaternion_bits','means_bits','tiles_words','camera_bits','center_bits','grad_normal_bits','matrix_bits','seed_normal_bits','seed_quaternion_bits')
OUTPUTS=('normal_bits','raw_quaternion_bits','clamped_quaternion_bits','first_accumulation_bits','accumulation_bits','forward_written','backward_written','forward_trace_words','backward_trace_words')
ARRAYS=INPUTS+OUTPUTS
FACTORS=(3,4,3,2,0,0,3,9,3,4,3,4,4,4,4,1,1,14,14)
GUARDS=[0x4b123456,0xcb765432,0xdeadbeef,0x13579bdf]
CANARY=0x41f80000
MAX_CASES=192
MAX_N=2048
MAX_FILE=16*1024*1024
MAGIC=b'LFPNCU01'
TEST_MAGIC=b'LFPNTS01'
POLICY={
 'normal_atol':3e-6,'normal_rtol':3e-5,
 'first_gradient_scaled_atol':3e-6,'first_gradient_rtol':4e-5,
 'second_gradient_scaled_atol':4e-6,'second_gradient_rtol':5e-5,
 'gradient_atol_formula':'scaled_atol / sqrt(sum of raw quaternion component squares in binary64)',
 'authority':'Unchanged numeric comparison bounds from frozen primitive-normal GPU tests. Not CUDA or Apple qualification.',
 'finite_only':True,'refusal_output_bits':'exact','invisible_output_bits':'exact',
 'raw_differences':'Retain every raw bit difference including signed zeros even when numeric policy passes.',
 'case_specific_bounds':False,'post_capture_changes':'Forbidden',
 'repeat':'Two separately launched workloads with fresh allocation/initialization; retain both, never synthesize or select a best repeat.'}
SSH_OPTIONS=['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','-o','ConnectionAttempts=1','-o','UpdateHostKeys=no','-o','ControlMaster=no','-o','ControlPath=none','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','PermitLocalCommand=no']
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(v):return hashlib.sha256(v).hexdigest()
def f32(v):
    try:return struct.unpack('<f',struct.pack('<f',v))[0]
    except OverflowError:return math.copysign(math.inf,v)
def bits(v):return struct.unpack('<I',struct.pack('<f',f32(v)))[0]
def value(v):return struct.unpack('<f',struct.pack('<I',v))[0]
def words_bytes(v):return struct.pack('<'+'I'*len(v),*v)
def fnv64(data):
    result=14695981039346656037
    for b in data:result=((result^b)*1099511628211)&0xffffffffffffffff
    return result

def function_source(text,name):
    node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(text,node)+'\n'

def verify_sources():
    # The immutable extraction module uses read_text() without an encoding.
    # Fail closed if its effective startup encoding is not UTF-8; do not rewrite
    # frozen extraction/source bytes to accommodate a different locale.
    import codecs,locale
    if codecs.lookup(locale.getpreferredencoding(False)).name!='utf-8':
        raise ValueError('Frozen source reader requires UTF-8 startup; use python -X utf8')
    # Anchor inventory files themselves, not just their mutable entries.
    for name, expected in [('sources/inventory.json','609fd951e8675fe3978798ba956ebd7b062125e38397d4cb1f6f3784de7dac8d'),('reviewed/inventory.json','cc49f5582f2d27df29884d9cce0b148e00405cf7c8742faaa0d67219d6d1b284'),('primitive_normal_source.py','af0994dcc91e75db972e3552e2404d4a6c794ca954c95a1c4144bb2c996ab62c')]:
        if sha(read_regular(ROOT/name,MAX_FILE))!=expected:raise ValueError('Frozen inventory/extraction drift: '+name)
    inventory=json.loads((ROOT/'sources/inventory.json').read_text(encoding='utf-8'))
    if inventory['pin']!=PIN or len(inventory['files'])!=14:raise ValueError('Source pin')
    for item in inventory['files']:
        data=(ROOT/item['snapshot']).read_bytes()
        oid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if sha(data)!=item['sha256'] or oid!=item['git_blob']:raise ValueError('Pinned source drift: '+item['path'])
    for item in json.loads((ROOT/'reviewed/inventory.json').read_text(encoding='utf-8')):
        if sha((ROOT/item['snapshot']).read_bytes())!=item['sha256']:raise ValueError('Reviewed source drift')
    if (ROOT/'windows_ui_admission.py').read_bytes()!=(ROOT/'reviewed/windows_ui_admission.py').read_bytes():raise ValueError('Admission drift')
    return inventory

def check_case(c,outputs=False,parser_test=False):
    name=c['name']
    if not isinstance(name,str) or not name or len(name)>128 or any(not (x.isascii() and (x.isalnum() or x in '_-.')) for x in name):raise ValueError('Case name')
    for key in META[:5] if not outputs else META:
        if type(c[key])!=int:raise ValueError('Integer metadata: '+key)
    n=c['n']
    if not 1<=n<=MAX_N or c['mode'] not in (0,1) or c['applications'] not in (1,2):raise ValueError('Case bounds')
    if c['native_forward_refusal'] not in (0,1) or c['native_backward_refusal'] not in (0,1):raise ValueError('Native outcome declaration')
    for key,factor in zip(ARRAYS,FACTORS):
        if key not in INPUTS and not outputs:continue
        v=c[key];size=12 if key=='camera_bits' else 3 if key=='center_bits' else factor*n
        if type(v)!=list or len(v)!=size or any(type(w)!=int or not 0<=w<2**32 for w in v):raise ValueError('Array bound/word: '+key)
    if outputs:
        authority=0 if parser_test else 1
        if c['groups']!=(n+255)//256 or any(c[k]!=authority for k in ('forward_authority','backward_authority','accumulation_authority')):raise ValueError('Capture authority')
        if any(w not in (0,1) for k in ('forward_written','backward_written') for w in c[k]):raise ValueError('Written flag')
    elif 'input_sha256' in c:
        if set(c)!=set(INPUTS)|set(META[:5])|{'name','input_sha256'}:raise ValueError('Input field inventory')
        if c['input_sha256']!=sha(canonical({k:v for k,v in c.items() if k!='input_sha256'})):raise ValueError('Input identity')

def strict_json(data,limit=MAX_FILE):
    if len(data)>limit:raise ValueError('JSON byte bound')
    def pairs(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('Duplicate JSON key')
            d[k]=v
        return d
    def reject(_):raise ValueError('Nonfinite JSON number')
    result=json.loads(data,object_pairs_hook=pairs,parse_constant=reject)
    # Also rejects numeric exponent overflow, e.g. 1e999.
    canonical(result)
    return result

def read_regular(path,limit=MAX_FILE):
    if os.name=='nt':return read_windows_regular(path,limit)
    path=Path(path)
    for p in (path,*path.parents):
        if p.is_symlink():raise ValueError('Symlink path')
    flags=os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0)
    fd=os.open(path,flags)
    try:
        before=os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size>limit:raise ValueError('Regular bounded single-link file required')
        data=bytearray()
        while True:
            block=os.read(fd,min(65536,limit+1-len(data)))
            if not block:break
            data.extend(block)
            if len(data)>limit:raise ValueError('File byte bound')
        def identity(s):return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink)
        if identity(before)!=identity(os.fstat(fd)) or identity(before)!=identity(path.stat(follow_symlinks=False)) or len(data)!=before.st_size:raise ValueError('File changed during read')
        return bytes(data)
    finally:os.close(fd)

def manifest(folder):
    folder=Path(folder);files={}
    for p in sorted(folder.rglob('*')):
        if p.is_symlink():raise ValueError('Manifest symlink')
        if p.is_file() and p!=folder/'manifest.json':files[str(p.relative_to(folder))]=sha(read_regular(p,64000000))
    with (folder/'manifest.json').open('xb') as f:f.write(canonical({'files':files})+b'\n')
    return files

def verify_manifest(folder):
    files=strict_json(read_regular(folder/'manifest.json'))['files']
    actual=set()
    for p in folder.rglob('*'):
        if p.is_symlink():raise ValueError('Manifest symlink')
        if p.is_file() and p!=folder/'manifest.json':actual.add(str(p.relative_to(folder)))
    if actual!=set(files):raise ValueError('Manifest inventory')
    for name,h in files.items():
        p=folder/name
        if Path(name).is_absolute() or '..' in Path(name).parts or not p.resolve().is_relative_to(folder.resolve()) or sha(read_regular(p,64000000))!=h:raise ValueError('Manifest hash/path')
    return files
