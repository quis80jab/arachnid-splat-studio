"""Offline only. All made-up observations below are in-memory parser/audit mocks.
No mock is published as a CUDA fixture; no native Session or remote process runs.
"""
import copy
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from primitive_normal_common import *
from primitive_normal_protocol import *
from primitive_normal_cases import inputs,fixture
from primitive_normal_source import prepare_source
from primitive_normal_audit import binary_fixture,audit_run,audit_provenance,finalize,binding_text
from primitive_normal_process import bounded_run
import cuda_primitive_normal_reference as controller


def request():
    return dict(schema_version=1,pinned_ref=PIN,reference_kind='extracted_pinned_cuda_kernels_nvrtc',
      attempt_identity=dict(uuid='00000000-0000-4000-8000-000000000001',prepared_at_utc='2026-09-21T00:00:00+00:00'),
      source=prepare_source(),inputs=inputs(),packages=strict_json(read_regular(ROOT/'reviewed/cached-packages.json')),
      numeric_policy=POLICY,execution_admission=controller.admission.POLICY,guards=GUARDS,canary=CANARY,
      array_fields=list(ARRAYS),input_fields=list(INPUTS),output_fields=list(OUTPUTS),metadata_fields=list(META),not_validated=controller.EXCLUSIONS,
      bounds=BOUNDS,original_source_wrapper_executed=False,owned_code_sha256={p:sha(read_regular(ROOT/p)) for p in controller.OWNED_CODE})

def validate(r):
    return validate_request(r,inputs(),prepare_source(),strict_json(read_regular(ROOT/'reviewed/cached-packages.json')),controller.admission.POLICY,controller.EXCLUSIONS,controller.OWNED_CODE)

def mock_case():
    c=fixture('SYNTHETIC_ONLY');c['tiles_words']=[0,0];c['input_sha256']=sha(canonical(c));original=copy.deepcopy(c)
    c.update(groups=1,forward_authority=1,backward_authority=1,accumulation_authority=1)
    for k,factor in zip(ARRAYS,FACTORS):
        if k in OUTPUTS:c[k]=[0]*factor
    c['normal_bits']=c['seed_normal_bits'][:]
    c['first_accumulation_bits']=c['accumulation_bits']=c['seed_quaternion_bits'][:]
    c['forward_trace_words']=[CANARY]*14;c['backward_trace_words']=[CANARY]*14
    c['readonly_after']={k:c[k][:] for k in INPUTS}
    c['launches']=[dict(kernel=k,groups=1,threads=256) for k in ('forward','backward','accumulate')]
    keys=set(INPUTS)|set(OUTPUTS)-{'first_accumulation_bits'}
    c['guards']={k:dict(prefix=GUARDS[:],suffix=GUARDS[:]) for k in keys}
    c['device_payload_sha256']={k:sha(words_bytes(c[k])) for k in keys}
    c['output_sha256']={k:sha(words_bytes(c[k])) for k in ARRAYS};c['authority_notes']=['SYNTHETIC TEST MOCK, NOT CUDA']
    return original,c

def metadata_mock(r):
    # Only checks envelope validation. NOT executable/artifact authenticity.
    import base64
    packages=copy.deepcopy(r['packages'])
    for p in packages:p['archive']='C:/synthetic-scratch/'+p['filename']
    return dict(schema_version=1,reference_kind=r['reference_kind'],request_sha256=sha(canonical(r)+b'\n'),source_sha256=r['source']['sha256'],pinned_ref=PIN,
     supervisor_child_started=True,supervisor_child_completed=True,supervisor_child_timeout_killed=False,downloaded_bytes_this_run=0,peak_owned_device_payload_bytes=1024,
     packages=packages,host=dict(machine='scanstation2',python_utf8_mode=1,stdin_encoding='utf-8',stdout_encoding='utf-8',os='Windows-TEST',driver=dict(compute_capability=[7,5],device_ordinal=0,device_name='NVIDIA GeForce RTX 2080',api_version=12080,sha256='1'*64,path='C:/Windows/System32/nvcuda.dll')),
     build=dict(nvrtc_version=[12,8],options=['--std=c++20','--gpu-architecture=sm_75','--use_fast_math','--include-path=C:/synthetic/dependencies/nvidia/cuda_cccl/include'],lowered_names={k:'SYNTHETIC_'+k for k in r['source']['symbols']},dlls=[dict(sha256='2'*64,bytes=1)]*2,compiler_log='SYNTHETIC ONLY',artifacts={k:dict(bytes=4,sha256=sha(b'TEST'),base64=base64.b64encode(b'TEST').decode()) for k in ('ptx','cubin')}),
     cases=len(r['inputs']),timings=[dict(repeat=i,case=c['name'],synchronized_host_seconds=0) for i in (1,2) for c in r['inputs']])

class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.r=request()
    def test_frozen_source(self):
        self.assertEqual(len(verify_sources()['files']),14)
        self.assertEqual(len(self.r['source']['excerpts']),12)
        self.assertEqual(self.r['source']['sha256'],'00928a1968d4506567ba0b12e6f6c07b333b63004546517300e743a90f136cd1')
    def test_request(self):self.assertTrue(validate(self.r))
    def test_workload(self):self.assertEqual(check_workload(inputs()),dict(cases=108,primitives=3928,launches_per_repeat=328))
    def test_worker_static(self):
        worker,provenance=controller.build_worker();compile(worker,'worker','exec');compile(controller.bootstrap_source(),'bootstrap','exec')
        self.assertNotIn('urllib',worker);self.assertNotIn('urlopen',worker)
        self.assertLess(worker.index('validate_request(request,**EXPECTED)'),worker.index('print(json.dumps(remote_worker(request'))
        self.assertEqual(sha(worker.encode()),provenance['worker_sha256'])
    def test_no_grant_no_process(self):
        with patch.object(controller,'bounded_run',side_effect=AssertionError('Process forbidden')):
            with self.assertRaises(ValueError):controller.capture(ROOT/'prepared/not-real','f'*64,False)
    def test_case_input_sha(self):
        c=inputs()[0];c['scales_bits'][0]^=1
        with self.assertRaises(ValueError):check_case(c)
    def test_integer_bool(self):
        for k in META[:5]:
            c=fixture('test');c[k]=True
            with self.assertRaises(ValueError):check_case(c)
    def test_word_bool(self):
        c=fixture('test');c['quaternion_bits'][0]=True
        with self.assertRaises(ValueError):check_case(c)
    def test_word_overflow(self):
        for v in (-1,2**32):
            c=fixture('test');c['quaternion_bits'][0]=v
            with self.assertRaises(ValueError):check_case(c)
    def test_duplicate_cases(self):
        c=fixture('test')
        with self.assertRaises(ValueError):check_workload([c,c])
    def test_aggregate(self):
        with self.assertRaises(ValueError):check_workload([fixture('p'+str(i),2048) for i in range(5)])
    def test_launch_bound(self):
        cs=[fixture('p'+str(i)) for i in range(129)]
        for c in cs:c['applications']=2
        with self.assertRaises(ValueError):check_workload(cs)
    def test_json_duplicate(self):
        with self.assertRaises(ValueError):strict_json(b'{"n":1,"n":2}')
    def test_json_nonfinite(self):
        for data in (b'NaN',b'Infinity',b'1e999'):
            with self.assertRaises(ValueError):strict_json(data)
    def test_json_bound(self):
        with self.assertRaises(ValueError):strict_json(b'{}',1)
    def test_symlink_and_hardlink(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            d=Path(t);p=d/'input';p.write_bytes(b'word');(d/'soft').symlink_to(p)
            with self.assertRaises(ValueError):read_regular(d/'soft')
            os.link(p,d/'hard')
            with self.assertRaises(ValueError):read_regular(p)
    def test_ancestor_symlink(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            d=Path(t);(d/'real').mkdir();(d/'real/file').write_bytes(b'word');(d/'link').symlink_to(d/'real',target_is_directory=True)
            with self.assertRaises(ValueError):read_regular(d/'link/file')
    def test_file_budget(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            p=Path(t)/'input';p.write_bytes(b'word')
            with self.assertRaises(ValueError):read_regular(p,3)
    def test_manifest(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            d=Path(t);(d/'input').write_bytes(b'word');manifest(d);verify_manifest(d)
            (d/'input').write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_manifest(d)
    def test_manifest_unowned(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            d=Path(t);(d/'input').write_bytes(b'word');manifest(d);(d/'extra').write_bytes(b'x')
            with self.assertRaises(ValueError):verify_manifest(d)
    def test_manifest_exclusive(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            d=Path(t);manifest(d)
            with self.assertRaises(FileExistsError):manifest(d)
    def test_mock_audit_only(self):
        original,c=mock_case();self.assertTrue(audit_run([original],[c]))
    def test_writer_synthetic_label(self):
        _,c=mock_case()
        for key in META[-3:]:c[key]=0
        b=binary_fixture([c],1,'1'*64,'2'*64,'3'*64,True);self.assertEqual(b[:8],b'LFPNTS01')
        with self.assertRaises(ValueError):binary_fixture([c],1,'1'*64,'2'*64,'3'*64,False)
    def test_writer_cannot_relabel_authority(self):
        _,c=mock_case()
        with self.assertRaises(ValueError):binary_fixture([c],1,'1'*64,'2'*64,'3'*64,True)
    def test_mock_metadata_only(self):self.assertEqual(audit_provenance(self.r,metadata_mock(self.r)),{'cubin':b'TEST','ptx':b'TEST'})
    def test_bad_audit_publishes_no_fixture(self):
        r=metadata_mock(self.r);r['runs']=[[],[]];r['status']='actual_cuda_executed_pending_offline_audit';r['request_sha256']='f'*64
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            with self.assertRaises(ValueError):finalize(Path(t),self.r,r)
            self.assertEqual(list(Path(t).iterdir()),[])
    def test_incomplete_never_publishes_binding(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            summary=finalize(Path(t),self.r,{})
            self.assertFalse(summary['structural_passed']);self.assertFalse((Path(t)/'capture_binding.hpp').exists())
    def test_binding_sha_identities(self):
        b=binding_text([dict(path='fixture.bin',sha256='4'*64,repeat=1)],'1'*64,'2'*64,'3'*64)
        for h in ('1','2','3','4'):self.assertIn(h*64,b)
        self.assertNotIn('fnv',b.lower())
    def test_old_windows_encoding_failure(self):
        import io
        old=ROOT/'prepared/20260921T042438098192Z/authored-worker.py'
        text=read_regular(old).decode('utf-8')
        # Windows text output translates LF to CRLF before legacy-codepage
        # encoding. This reproduces the actual saved error position, not just
        # a hand-authored example of a Unicode error.
        target=io.TextIOWrapper(io.BytesIO(),encoding='cp1252',newline='\r\n')
        try:
            with self.assertRaises(UnicodeEncodeError) as error:target.write(text)
            self.assertEqual(error.exception.start,1405122)
            self.assertEqual(error.exception.object[error.exception.start],'≈')
        finally:target.close()
    def test_bootstrap_utf8_under_windows_text_defaults(self):
        import contextlib,io
        worker,_=controller.build_worker();bootstrap=controller.bootstrap_source()
        self.assertIn('≈',worker)
        # Run the exact generated bootstrap with a deterministic process
        # boundary refusal. No process, DLL, compiler, GPU or network is run.
        # Empty packages are a TRANSPORT UNIT FIXTURE, never a prepared request.
        r=copy.deepcopy(self.r);r['packages']=[]
        observed=[];original_write=Path.write_text;original_read=Path.read_text
        def windows_write(path,data,encoding=None,errors=None,newline=None):
            return original_write(path,data,encoding=encoding or 'cp1252',errors=errors,newline='\r\n' if newline is None else newline)
        def windows_read(path,encoding=None,errors=None):return original_read(path,encoding=encoding or 'cp1252',errors=errors)
        def no_process(argv,**kwargs):
            observed.append(argv)
            self.assertEqual(argv[1:5],['-E','-X','utf8','-B'])
            self.assertFalse(kwargs['shell'])
            raise RuntimeError('OFFLINE boundary refusal ≈')
        with tempfile.TemporaryDirectory(dir=ROOT/'verification') as t:
            with patch('tempfile.gettempdir',return_value=t),patch.object(Path,'write_text',windows_write),patch.object(Path,'read_text',windows_read),patch('subprocess.Popen',side_effect=no_process),contextlib.redirect_stdout(io.StringIO()):
                exec(compile(bootstrap,'actual-generated-bootstrap','exec'),dict(WORKER=worker,REQUEST=r,SCRATCH_NAME='synthetic-encoding-test'))
            scratch=Path(t)/'synthetic-encoding-test'
            self.assertEqual((scratch/'worker.py').read_bytes(),worker.encode('utf-8'))
            self.assertEqual((scratch/'request.json').read_bytes(),canonical(r)+b'\n')
            result=strict_json((scratch/'supervisor-result.json').read_bytes())
            self.assertEqual(result['error'],'OFFLINE boundary refusal ≈')
            self.assertEqual(len(observed),1)
    def test_text_io_encoding_ast(self):
        import ast
        worker,_=controller.build_worker()
        for text in (read_regular(ROOT/'cuda_primitive_normal_reference.py').decode('utf-8'),read_regular(ROOT/'primitive_normal_common.py').decode('utf-8'),read_regular(ROOT/'verify_offline.py').decode('utf-8'),worker,controller.bootstrap_source()):
            for node in ast.walk(ast.parse(text)):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ('read_text','write_text'):
                    self.assertTrue(any(k.arg=='encoding' and isinstance(k.value,ast.Constant) and k.value.value=='utf-8' for k in node.keywords),ast.unparse(node))
    def test_frozen_reader_refuses_non_utf8_locale(self):
        with patch('locale.getpreferredencoding',return_value='cp1252'):
            with self.assertRaisesRegex(ValueError,'UTF-8 startup'):verify_sources()
    def test_python_utf8_startup_overrides_environment(self):
        with patch.dict(os.environ,{'PYTHONIOENCODING':'cp1252','PYTHONUTF8':'0'}):
            r=bounded_run([sys.executable,'-E','-X','utf8','-B','-c','import json,sys;print(json.dumps([sys.flags.utf8_mode,sys.stdin.encoding,sys.stdout.encoding,"≈"],ensure_ascii=False))'],timeout=2)
        self.assertEqual(r['returncode'],0);self.assertIsNone(r['failure'])
        self.assertEqual(strict_json(r['stdout']),[1,'utf-8','utf-8','≈'])
    def test_metadata_requires_utf8_startup(self):
        for key,value in [('python_utf8_mode',0),('python_utf8_mode',True),('stdin_encoding','cp1252'),('stdout_encoding','cp1252')]:
            r=metadata_mock(self.r);r['host'][key]=value
            with self.assertRaisesRegex(ValueError,'UTF-8 startup'):audit_provenance(self.r,r)
    def test_bounded_success(self):
        r=bounded_run([sys.executable,'-c','import sys;sys.stdout.buffer.write(sys.stdin.buffer.read());sys.stderr.write("err")'],b'word',timeout=2)
        self.assertEqual(r['stdout'],b'word');self.assertEqual(r['stderr'],b'err');self.assertIsNone(r['failure']);self.assertTrue(r['child_reaped'])
    def test_bounded_stdout(self):
        r=bounded_run([sys.executable,'-c','import sys;sys.stdout.buffer.write(b"x"*100000)'],timeout=2,stdout_limit=100)
        self.assertEqual(len(r['stdout']),100);self.assertIsNotNone(r['failure']);self.assertTrue(r['child_reaped'])
    def test_bounded_stderr(self):
        r=bounded_run([sys.executable,'-c','import sys;sys.stderr.buffer.write(b"x"*100000)'],timeout=2,stderr_limit=100)
        self.assertEqual(len(r['stderr']),100);self.assertIsNotNone(r['failure'])
    def test_timeout(self):
        r=bounded_run([sys.executable,'-c','import time;time.sleep(10)'],timeout=.1)
        self.assertEqual(r['failure'],'timeout');self.assertTrue(r['child_reaped']);self.assertNotEqual(r['returncode'],0)
    def test_nonzero_exit(self):
        r=bounded_run([sys.executable,'-c','raise SystemExit(7)'],timeout=2)
        self.assertEqual(r['returncode'],7)

# Mutation-based tests recompute no digest unless the mutation targets that layer.
for key,value_ in [('schema_version',2),('pinned_ref','0'*40),('bounds',{**BOUNDS,'repeats':3}),('guards',[0]*4),('input_fields',[]),('original_source_wrapper_executed',True),('owned_code_sha256',{}),('numeric_policy',{**POLICY,'normal_atol':1}),('unknown',1)]:
    def test(self,k=key,v=value_):
        r=copy.deepcopy(self.r);r[k]=v
        with self.assertRaises((ValueError,KeyError)):validate(r)
    setattr(Offline,'test_request_mutation_'+key,test)
for field in ('readonly_after','guards','launches','output_sha256','device_payload_sha256','normal_bits','forward_written','backward_written'):
    def test(self,k=field):
        original,c=mock_case()
        if k in ('normal_bits','forward_written','backward_written'):c[k][0]^=1
        else:c[k]={} if isinstance(c[k],dict) else []
        with self.assertRaises((ValueError,KeyError)):audit_run([original],[c])
    setattr(Offline,'test_audit_mutation_'+field,test)
for field,value_ in [('request_sha256','f'*64),('source_sha256','f'*64),('pinned_ref','0'*40),('downloaded_bytes_this_run',1),('peak_owned_device_payload_bytes',1048577),('supervisor_child_completed',False),('supervisor_child_timeout_killed',True),('packages',[]),('cases',0),('timings',[])]:
    def test(self,k=field,v=value_):
        r=metadata_mock(self.r);r[k]=v
        with self.assertRaises((ValueError,KeyError)):audit_provenance(self.r,r)
    setattr(Offline,'test_metadata_mutation_'+field,test)
if __name__=='__main__':unittest.main()
