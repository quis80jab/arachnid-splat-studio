"""One read-only metadata/hash diagnostic for the single coordinator-owned file."""
import hashlib,json,os,platform,stat,sys,time
PATH=r'C:\Users\VFL\AppData\Local\Temp\lfs-cuda-primitive-normal-20260921T043658254239Z\request.json'
EXPECTED_SHA='c51671d35759b69035800eb013a8fa75033a453a18bc240cc69c05af39acb0ff'
FIELDS=('st_mode','st_dev','st_ino','st_nlink','st_uid','st_gid','st_size','st_atime','st_atime_ns','st_mtime','st_mtime_ns','st_ctime','st_ctime_ns','st_birthtime','st_birthtime_ns','st_file_attributes','st_reparse_tag')
IDENTITY=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_nlink')
def fields(s):return {key:getattr(s,key,None) for key in FIELDS}
def different(a,b):return [key for key in IDENTITY if a[key]!=b[key]]
r=dict(python_version=sys.version,platform=platform.platform(),comparison_labels={})
fd=None
try:
    if os.name!='nt':raise ValueError('wrong_platform')
    r['pre_stat']=fields(os.stat(PATH));r['pre_lstat']=fields(os.lstat(PATH))
    if not stat.S_ISREG(r['pre_lstat']['st_mode']) or r['pre_lstat']['st_nlink']!=1 or r['pre_lstat']['st_size']>16*1024*1024 or (r['pre_lstat']['st_file_attributes'] or 0)&0x400:raise ValueError('not_bounded_regular_single_link_file')
    fd=os.open(PATH,os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOINHERIT',0))
    r['pre_fstat']=fields(os.fstat(fd));digest=hashlib.sha256();count=0;deadline=time.monotonic()+10
    while True:
        if time.monotonic()>deadline:raise ValueError('read_deadline')
        block=os.read(fd,min(65536,16*1024*1024+1-count))
        if not block:break
        count+=len(block)
        if count>16*1024*1024:raise ValueError('read_byte_limit')
        digest.update(block)
    r['post_fstat']=fields(os.fstat(fd));r['post_stat']=fields(os.stat(PATH));r['post_lstat']=fields(os.lstat(PATH))
    r['byte_count']=count;r['sha256']=digest.hexdigest()
    r['comparison_labels']=dict(
      pre_fstat_vs_post_fstat_different_fields=different(r['pre_fstat'],r['post_fstat']),
      pre_fstat_vs_post_lstat_different_fields=different(r['pre_fstat'],r['post_lstat']),
      pre_stat_vs_post_stat_different_fields=different(r['pre_stat'],r['post_stat']),
      pre_lstat_vs_post_lstat_different_fields=different(r['pre_lstat'],r['post_lstat']),
      pre_stat_vs_pre_lstat_different_fields=different(r['pre_stat'],r['pre_lstat']),
      byte_count_matches_pre_fstat=count==r['pre_fstat']['st_size'],
      sha256_matches_granted_request=digest.hexdigest()==EXPECTED_SHA)
except Exception as e:
    r['comparison_labels']['diagnostic_refused']=type(e).__name__
finally:
    if fd is not None:os.close(fd)
print(json.dumps(r,sort_keys=True,allow_nan=False))
