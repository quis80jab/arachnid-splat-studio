"""CPU-only identity regressions; legacy Windows-stat disagreements are mocked."""
import stat
import copy
import ctypes
import json
import os
import types
import unittest
from unittest.mock import Mock,patch
from primitive_normal_common import ROOT,function_source

FIELDS=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_nlink')
def fake_stat(**overrides):
    values=dict(st_dev=7,st_ino=101,st_size=4,st_mtime_ns=1000000123,st_ctime_ns=1000000456,st_nlink=1,st_mode=stat.S_IFREG|0o600)
    values.update(overrides);return types.SimpleNamespace(**values)

def legacy_read(before,after,path_after,blocks=(b'word',b'')):
    class FakePath:
        parents=()
        def __init__(self,_):pass
        def is_symlink(self):return False
        def stat(self,**kwargs):return path_after
    api=types.SimpleNamespace(O_RDONLY=0,open=Mock(return_value=9),fstat=Mock(side_effect=[before,after]),read=Mock(side_effect=list(blocks)),close=Mock())
    env=dict(Path=FakePath,os=api,stat=stat,MAX_FILE=16*1024*1024)
    frozen=(ROOT/'prepared/20260921T043510210571Z/primitive_normal_common.py').read_bytes().decode('utf-8')
    exec(function_source(frozen,'read_regular'),env)
    return lambda:env['read_regular']('owned-request.json'),api

class LegacyIdentity(unittest.TestCase):
    def test_legacy_same_fields_succeeds(self):
        read,api=legacy_read(fake_stat(),fake_stat(),fake_stat())
        self.assertEqual(read(),b'word');api.close.assert_called_once_with(9)
    def test_mocked_windows_dev_api_disagreement_refuses(self):
        read,api=legacy_read(fake_stat(st_dev=2),fake_stat(st_dev=2),fake_stat(st_dev=0x3aaaff11))
        with self.assertRaisesRegex(ValueError,'File changed'):read()
        api.close.assert_called_once_with(9)
    def test_mocked_windows_ino_api_disagreement_refuses(self):
        read,_=legacy_read(fake_stat(st_ino=0),fake_stat(st_ino=0),fake_stat(st_ino=0x2000000000000000022))
        with self.assertRaisesRegex(ValueError,'File changed'):read()
    def test_mocked_windows_timestamp_precision_disagreement_refuses(self):
        read,_=legacy_read(fake_stat(st_mtime_ns=1000000000),fake_stat(st_mtime_ns=1000000000),fake_stat(st_mtime_ns=1000000123))
        with self.assertRaisesRegex(ValueError,'File changed'):read()
    def test_transient_descriptor_change_refuses_even_if_path_restored(self):
        for key in FIELDS:
            before=fake_stat();after=fake_stat(**{key:getattr(before,key)+1})
            read,_=legacy_read(before,after,before)
            with self.subTest(field=key),self.assertRaisesRegex(ValueError,'File changed'):read()
    def test_path_replacement_refuses(self):
        read,_=legacy_read(fake_stat(),fake_stat(),fake_stat(st_ino=102))
        with self.assertRaisesRegex(ValueError,'File changed'):read()
    def test_short_read_refuses(self):
        read,_=legacy_read(fake_stat(),fake_stat(),fake_stat(),(b'wor',b''))
        with self.assertRaisesRegex(ValueError,'File changed'):read()
    def test_hardlink_refuses(self):
        read,_=legacy_read(fake_stat(st_nlink=2),fake_stat(),fake_stat())
        with self.assertRaisesRegex(ValueError,'single-link'):read()



from primitive_normal_windows_file import (WindowsFileAPI,read_windows_regular,
    canonical_windows_path,identity,IDENTITY_FIELDS)

OWNED=r'C:\Users\VFL\AppData\Local\Temp\owned\request.json'
def win_stat(**overrides):
    s=fake_stat(st_birthtime_ns=999999999,st_file_attributes=32,st_reparse_tag=0)
    for k,v in overrides.items():setattr(s,k,v)
    return s

class FakeWindowsAPI:
    def __init__(self,data=b'word',descriptor=None,path=None):
        self.data=data;self.offset=0;self.closed=[];self.opened=[];self.snapshot_calls={};self.path_calls=0
        self.descriptor=identity(descriptor or win_stat(st_size=len(data)))
        self.path=identity(path or win_stat(st_size=len(data),st_ctime_ns=999999999))
        self.final=canonical_windows_path(OWNED);self.mutate=lambda fd,call,result:result
        self.path_mutate=lambda call,result:result;self.open_failure=False
    def path_snapshot(self,path):
        self.path_calls+=1;return self.path_mutate(self.path_calls,self.path)
    def open_fd(self,path):
        if self.open_failure and self.opened:raise OSError('Sharing/identity uncertainty')
        fd=10+len(self.opened);self.opened.append(fd);return fd
    def snapshot(self,fd):
        count=self.snapshot_calls.get(fd,0)+1;self.snapshot_calls[fd]=count
        return self.mutate(fd,count,(self.descriptor,self.final))
    def read(self,fd,n):
        b=self.data[self.offset:self.offset+n];self.offset+=len(b);return b
    def close(self,fd):self.closed.append(fd)

def replace_field(result,key,value):
    fields=list(result[0]);fields[IDENTITY_FIELDS.index(key)]=value
    return tuple(fields),result[1]

class WindowsIdentity(unittest.TestCase):
    def test_different_stat_fstat_ctime_succeeds_without_losing_fields(self):
        api=FakeWindowsAPI();self.assertNotEqual(api.path,api.descriptor)
        self.assertEqual(read_windows_regular(OWNED,16,api),b'word')
        self.assertEqual(api.closed,[11,10]);self.assertEqual(api.snapshot_calls,{10:3,11:2});self.assertEqual(api.path_calls,2)
    def test_exact_observed_windows_stat_records(self):
        evidence=ROOT/'diagnostics/request-stat-043658/response.json'
        r=json.loads(evidence.read_bytes())
        self.assertEqual(r['comparison_labels']['pre_fstat_vs_post_lstat_different_fields'],['st_ctime_ns'])
        self.assertEqual(r['comparison_labels']['pre_fstat_vs_post_fstat_different_fields'],[])
        self.assertTrue(r['comparison_labels']['sha256_matches_granted_request'])
        fd=types.SimpleNamespace(**r['pre_fstat']);path=types.SimpleNamespace(**r['pre_lstat'])
        # Only bytes are synthetic; metadata is the actual single-file diagnostic.
        api=FakeWindowsAPI(data=b'x'*r['byte_count'],descriptor=fd,path=path)
        self.assertEqual(len(read_windows_regular(OWNED,16*1024*1024,api)),r['byte_count'])
    def test_all_descriptor_fields_remain_exact(self):
        for field in IDENTITY_FIELDS:
            api=FakeWindowsAPI();index=IDENTITY_FIELDS.index(field)
            api.mutate=lambda fd,n,result,k=field,i=index: replace_field(result,k,result[0][i]+1) if fd==10 and n==2 else result
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'descriptor changed'):read_windows_regular(OWNED,16,api)
            self.assertEqual(api.closed,[10])
    def test_all_reopened_path_descriptor_fields_remain_exact(self):
        for field in IDENTITY_FIELDS:
            api=FakeWindowsAPI();index=IDENTITY_FIELDS.index(field)
            api.mutate=lambda fd,n,result,k=field,i=index: replace_field(result,k,result[0][i]+1) if fd==11 else result
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'no longer names'):read_windows_regular(OWNED,16,api)
            self.assertEqual(api.closed,[11,10])
    def test_all_path_stat_fields_checked_with_same_api(self):
        for index,field in enumerate(IDENTITY_FIELDS):
            api=FakeWindowsAPI()
            api.path_mutate=lambda n,result,i=index: tuple(v+1 if j==i else v for j,v in enumerate(result)) if n==2 else result
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'path metadata'):read_windows_regular(OWNED,16,api)
            self.assertEqual(api.closed,[11,10])
    def test_transient_descriptor_change_is_not_erased_by_restored_final_state(self):
        api=FakeWindowsAPI()
        api.mutate=lambda fd,n,result:replace_field(result,'st_ctime_ns',0) if fd==10 and n==2 else result
        with self.assertRaisesRegex(ValueError,'descriptor changed'):read_windows_regular(OWNED,16,api)
    def test_changes_during_final_proof_refuse(self):
        for descriptor,call in [(10,3),(11,2)]:
            api=FakeWindowsAPI();api.mutate=lambda fd,n,result:replace_field(result,'st_ino',909) if fd==descriptor and n==call else result
            with self.assertRaisesRegex(ValueError,'final proof'):read_windows_regular(OWNED,16,api)
            self.assertEqual(api.closed,[11,10])
    def test_final_handle_path_redirect_refuses(self):
        api=FakeWindowsAPI();api.final=canonical_windows_path(r'C:\foreign\request.json')
        with self.assertRaisesRegex(ValueError,'identity/path'):read_windows_regular(OWNED,16,api)
        self.assertEqual(api.closed,[10])
    def test_reopen_handle_redirect_refuses_even_with_same_metadata(self):
        api=FakeWindowsAPI();api.mutate=lambda fd,n,r:(r[0],canonical_windows_path(r'C:\foreign\request.json')) if fd==11 else r
        with self.assertRaisesRegex(ValueError,'no longer names'):read_windows_regular(OWNED,16,api)
    def test_unsupported_identity_fields_fail_closed(self):
        for field,value in [('st_ino',0),('st_dev',0),('st_nlink',2),('st_mode',stat.S_IFDIR),('st_file_attributes',0x400),('st_reparse_tag',1),('st_size',-1)]:
            api=FakeWindowsAPI(descriptor=win_stat(**{field:value}))
            with self.subTest(field=field),self.assertRaises(ValueError):read_windows_regular(OWNED,16,api)
            self.assertEqual(api.closed,[10])
    def test_missing_or_boolean_native_field_refuses(self):
        for value in (None,True):
            with self.assertRaisesRegex(ValueError,'Unsupported Windows'):identity(win_stat(st_birthtime_ns=value))
    def test_short_and_growing_file_refuse(self):
        for data,size,limit in [(b'wor',4,16),(b'words',4,4),(b'words',4,16)]:
            api=FakeWindowsAPI(data=data,descriptor=win_stat(st_size=size),path=win_stat(st_size=size))
            with self.assertRaises(ValueError):read_windows_regular(OWNED,limit,api)
            self.assertEqual(api.closed[-1],10)
    def test_binary_newlines_and_control_z_preserved(self):
        data=b'first\r\nsecond\x1a\n';api=FakeWindowsAPI(data)
        self.assertEqual(read_windows_regular(OWNED,64,api),data)
    def test_reopen_failure_closes_owned_original(self):
        api=FakeWindowsAPI();api.open_failure=True
        with self.assertRaises(OSError):read_windows_regular(OWNED,16,api)
        self.assertEqual(api.closed,[10])
    def test_snapshot_failure_closes_owned_handles(self):
        for fail_fd in (10,11):
            api=FakeWindowsAPI()
            def failure(fd,n,result):
                if fd==fail_fd:raise OSError('Injected handle query failure')
                return result
            api.mutate=failure
            with self.assertRaises(OSError):read_windows_regular(OWNED,16,api)
            self.assertEqual(api.closed,[10] if fail_fd==10 else [11,10])
    def test_read_error_closes_owned_descriptor(self):
        api=FakeWindowsAPI();api.read=Mock(side_effect=OSError('Injected read failure'))
        with self.assertRaises(OSError):read_windows_regular(OWNED,16,api)
        self.assertEqual(api.closed,[10])
    def test_empty_regular_file_bounded(self):
        api=FakeWindowsAPI(b'');self.assertEqual(read_windows_regular(OWNED,0,api),b'')
    def test_bad_limits_refuse_before_io(self):
        for limit in (-1,True,64000001):
            api=FakeWindowsAPI()
            with self.assertRaises(ValueError):read_windows_regular(OWNED,limit,api)
            self.assertEqual(api.opened,[])
    def test_path_scope_refusals_before_io(self):
        for path in ('relative',r'C:relative',r'\\server\share\request.json',r'\\.\PhysicalDrive0',r'C:\file:stream',r'C:\file.',r'C:\..\file',r'C:\file '):
            api=FakeWindowsAPI()
            with self.subTest(path=path),self.assertRaises(ValueError):read_windows_regular(path,16,api)
            self.assertEqual(api.opened,[])
    def test_extended_dos_handle_path_normalizes(self):
        self.assertEqual(canonical_windows_path('\\\\?\\'+OWNED),canonical_windows_path(OWNED))
    def test_reparse_ancestor_checks(self):
        class Entry:
            def __init__(self,value):self.value=value
            def lstat(self):return self.value
        for attributes in (0x400,0x410):
            leaf=Entry(win_stat());leaf.parents=(Entry(win_stat(st_mode=stat.S_IFDIR,st_file_attributes=attributes)),)
            with patch('primitive_normal_windows_file.Path',return_value=leaf):
                with self.assertRaisesRegex(ValueError,'reparse'):WindowsFileAPI.__new__(WindowsFileAPI).path_snapshot(OWNED)
    def api_for_open(self):
        api=WindowsFileAPI.__new__(WindowsFileAPI)
        api.C=types.SimpleNamespace(c_void_p=ctypes.c_void_p,get_last_error=lambda:5)
        api.create=Mock(return_value=123);api.get_type=Mock(return_value=1);api.close_handle=Mock(return_value=True)
        api.msvcrt=types.SimpleNamespace(open_osfhandle=Mock(return_value=9))
        return api
    def test_createfile_rights_share_flags_and_binary_fd(self):
        api=self.api_for_open()
        with patch.object(os,'O_BINARY',0x8000,create=True),patch.object(os,'O_NOINHERIT',0x80,create=True):
            self.assertEqual(api.open_fd(OWNED),9)
        api.create.assert_called_once_with(OWNED,0x80000000,1,None,3,0x00200000|0x08000000,None)
        api.msvcrt.open_osfhandle.assert_called_once_with(123,os.O_RDONLY|0x8000|0x80)
        api.close_handle.assert_not_called() # CRT descriptor now owns the handle.
    def test_untransferred_handle_closed_on_conversion_failure(self):
        api=self.api_for_open();api.msvcrt.open_osfhandle.side_effect=OSError('Injected conversion failure')
        with patch.object(os,'O_BINARY',0x8000,create=True),patch.object(os,'O_NOINHERIT',0x80,create=True):
            with self.assertRaises(OSError):api.open_fd(OWNED)
        api.close_handle.assert_called_once_with(123)
    def test_non_disk_refused_and_handle_closed(self):
        api=self.api_for_open();api.get_type.return_value=2
        with self.assertRaisesRegex(ValueError,'Disk regular'):api.open_fd(OWNED)
        api.close_handle.assert_called_once_with(123);api.msvcrt.open_osfhandle.assert_not_called()
    def test_sharing_violation_creates_no_owned_handle(self):
        api=self.api_for_open();api.create.return_value=ctypes.c_void_p(-1).value
        with self.assertRaises(OSError):api.open_fd(OWNED)
        api.close_handle.assert_not_called();api.msvcrt.open_osfhandle.assert_not_called()

if __name__=='__main__':unittest.main()
