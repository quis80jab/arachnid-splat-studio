"""Windows read-only file proof with same-API descriptor/path identity.

Uses the existing admission adapter's ctypes WinDLL/GetFinalPathNameByHandleW
and msvcrt.get_osfhandle pattern. Never compares path stat ctime with fstat ctime:
CPython 3.12 on the observed host reports different meanings through those APIs.
Every original descriptor identity field remains exact, including ctime.
"""
import ntpath
import os
from pathlib import Path
import stat

WINDOWS_IDENTITY_METHOD='readonly-share-locked-fstat-reopened-path-v1'
IDENTITY_FIELDS=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_nlink',
                 'st_mode','st_birthtime_ns','st_file_attributes','st_reparse_tag')

def identity(value):
    result=[]
    for name in IDENTITY_FIELDS:
        field=getattr(value,name,None)
        if type(field)!=int:raise ValueError('Unsupported Windows identity field: '+name)
        result.append(field)
    return tuple(result)

def canonical_windows_path(path):
    value=str(path)
    if value.startswith('\\\\?\\'):value=value[4:]
    if not 3<=len(value)<32760 or '\0' in value or not value[0].isascii() or not value[0].isalpha() or value[1:3]!=':\\' or ':' in value[2:]:
        raise ValueError('Absolute DOS file path required; UNC/device/streams unsupported')
    parts=value[3:].split('\\')
    if len(parts)>128 or any(p in ('.','..') or p.endswith((' ','.')) for p in parts):raise ValueError('Noncanonical Windows path')
    return ntpath.normcase(ntpath.normpath(value))

class WindowsFileAPI:
    def __init__(self):
        if os.name!='nt':raise RuntimeError('Windows handle proof requires Windows')
        import ctypes as C
        from ctypes import wintypes as W
        import msvcrt
        self.C,self.W,self.msvcrt=C,W,msvcrt
        self.kernel=C.WinDLL('kernel32',use_last_error=True)
        def bind(name,args,result):
            f=getattr(self.kernel,name);f.argtypes=args;f.restype=result;return f
        self.create=bind('CreateFileW',[W.LPCWSTR,W.DWORD,W.DWORD,C.c_void_p,W.DWORD,W.DWORD,W.HANDLE],W.HANDLE)
        self.close_handle=bind('CloseHandle',[W.HANDLE],W.BOOL)
        self.get_type=bind('GetFileType',[W.HANDLE],W.DWORD)
        self.final_path=bind('GetFinalPathNameByHandleW',[W.HANDLE,W.LPWSTR,W.DWORD,W.DWORD],W.DWORD)
    def fail(self,operation):raise OSError(self.C.get_last_error(),operation+' failed; file proof unavailable')
    def path_snapshot(self,path):
        # lstat every component: Windows junctions and all reparse types refuse,
        # including ones pathlib.is_symlink alone would miss.
        path=Path(path);parts=(path,*path.parents)
        if len(parts)>129:raise ValueError('Path component bound')
        leaf=None
        for i,p in enumerate(parts):
            current=p.lstat()
            attributes=getattr(current,'st_file_attributes',None)
            if type(attributes)!=int or attributes&0x400 or stat.S_ISLNK(current.st_mode):raise ValueError('Windows reparse component unsupported')
            if i==0:leaf=current
            elif not stat.S_ISDIR(current.st_mode):raise ValueError('Non-directory ancestor')
        return identity(leaf)
    def open_fd(self,path):
        # GENERIC_READ, FILE_SHARE_READ only, OPEN_EXISTING, OPEN_REPARSE_POINT.
        # Refuses incompatible existing writers and prevents new writes/deletes
        # while this handle is held. No create/truncate/write/delete rights.
        h=self.create(str(path),0x80000000,0x1,None,3,0x00200000|0x08000000,None)
        if h==self.C.c_void_p(-1).value:self.fail('CreateFileW read-only')
        transferred=False
        try:
            if self.get_type(h)!=1:raise ValueError('Disk regular file required')
            fd=self.msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY|os.O_NOINHERIT)
            if fd<0:raise OSError('Handle-to-descriptor conversion failed')
            transferred=True;return fd
        finally:
            if not transferred and not self.close_handle(h):self.fail('CloseHandle')
    def snapshot(self,fd):
        value=os.fstat(fd)
        h=self.W.HANDLE(self.msvcrt.get_osfhandle(fd))
        buffer=self.C.create_unicode_buffer(32768)
        length=self.final_path(h,buffer,len(buffer),0)
        if not 0<length<len(buffer):self.fail('GetFinalPathNameByHandleW')
        return identity(value),canonical_windows_path(buffer.value)
    def read(self,fd,count):return os.read(fd,count)
    def close(self,fd):os.close(fd)

def read_windows_regular(path,limit,api=None):
    """Return bytes only after complete proof. api injection is for CPU tests only."""
    if type(limit)!=int or not 0<=limit<=64000000:raise ValueError('Windows file byte limit')
    expected=canonical_windows_path(path);api=WindowsFileAPI() if api is None else api
    path_before=api.path_snapshot(path)
    fd=api.open_fd(path)
    try:
        before,actual_path=api.snapshot(fd)
        # Require real identifiers: legacy CRT zero IDs are not sufficient proof.
        fields=dict(zip(IDENTITY_FIELDS,before))
        if actual_path!=expected or not fields['st_dev'] or not fields['st_ino'] or not stat.S_ISREG(fields['st_mode']) or fields['st_nlink']!=1 or not 0<=fields['st_size']<=limit or fields['st_file_attributes']&0x400 or fields['st_reparse_tag']:
            raise ValueError('Unsupported Windows regular-file identity/path')
        data=bytearray()
        while True:
            block=api.read(fd,min(65536,limit+1-len(data)))
            if not block:break
            data.extend(block)
            if len(data)>limit:raise ValueError('File byte bound')
        if api.snapshot(fd)!=(before,expected):raise ValueError('Windows descriptor changed during read')
        # Keep fd held while reopening the same path with the same share/rights.
        # This compares fstat against fstat, retaining ctime and all other fields.
        second=api.open_fd(path)
        try:
            if api.snapshot(second)!=(before,expected):raise ValueError('Windows path no longer names read descriptor')
            if api.path_snapshot(path)!=path_before:raise ValueError('Windows path metadata/components changed during read')
            if api.snapshot(fd)!=(before,expected) or api.snapshot(second)!=(before,expected):raise ValueError('Windows file changed during final proof')
            if len(data)!=fields['st_size']:raise ValueError('Windows read byte count changed')
            return bytes(data)
        finally:api.close(second)
    finally:api.close(fd)
