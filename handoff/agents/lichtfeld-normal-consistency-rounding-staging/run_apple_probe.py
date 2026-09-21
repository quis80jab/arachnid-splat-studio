#!/usr/bin/env python3
"""Prepared bounded Apple diagnostic. DO NOT invoke execution without coordinator grant.
No CMake/Ninja build, no remote commands, no installation, no automatic retry.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,os,shlex,signal,subprocess,sys,time
ROOT=Path(__file__).resolve().parent
BUILD=Path('/Users/ben/work/lichtfeld-local-build/training')
CAPTURE=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')

def main():
 p=argparse.ArgumentParser();p.add_argument('--execute-after-coordinator-grant',action='store_true');args=p.parse_args()
 if not args.execute_after_coordinator_grant:raise SystemExit('No execution. Obtain explicit serialized GPU grant first.')
 stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
 out=ROOT/'evidence'/stamp;out.mkdir(parents=True,exist_ok=False)
 db=json.loads((BUILD/'compile_commands.json').read_text());e=next(x for x in db if x['file'].endswith('/regularization.cpp'))
 words=shlex.split(e['command']);flags=[];i=1
 while i<len(words):
  if words[i]=='-o':i+=2;continue
  if words[i] not in ('-c',e['file']):flags.append(words[i].replace('\\"','"'))
  i+=1
 ninja=(BUILD/'build.ninja').read_text();at=ninja.index('build lichtfeld_mac_normal_consistency_cuda_test:');block=ninja[at:ninja.index('\n\n',at)]
 libraries=shlex.split(next(x.split(' = ',1)[1] for x in block.splitlines() if x.strip().startswith('LINK_LIBRARIES =')))
 libraries=[str(BUILD/v) if not v.startswith(('/','-')) else v for v in libraries]
 binary=out/'apple-rounding-probe'
 compile_cmd=[words[0],*flags,'-I'+str(ROOT),'-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld',str(ROOT/'mac_normal_consistency_rounding_probe.cpp'),*libraries,'-o',str(binary)]
 fixture=CAPTURE/'fixtures-run-1.bin';raw=fixture.read_bytes();sha=hashlib.sha256(raw).hexdigest()
 if sha!='a9ad8da50eef6d0eeefb461e920115daf4247cf1e071f31ced8e29114a6bb669':raise RuntimeError('Immutable CUDA input checksum mismatch')
 h=14695981039346656037
 for b in raw:h=((h^b)*1099511628211)&((1<<64)-1)
 cmd=[str(binary),'--execute-gpu','--fixture',str(fixture),'--fnv64',str(h),'--shader-dir',str(ROOT/'validation'),'--report',str(out/'apple-probe.json')]
 journal={'schema':1,'compile_command':compile_cmd,'device_command':cmd,'fixture_sha256':sha,'device_timeout_seconds':30,'gpu_live_logical_bytes_bound':1048576,'no_remote_commands':True,'no_retry':True,'gpu_started':False,'gpu_slot_released':False}
 journal['inputs']={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [ROOT/'mac_normal_consistency_rounding_probe.cpp',ROOT/'validation/rounding_probe_baseline.spv',ROOT/'validation/rounding_probe_candidate.spv']}
 (out/'journal.json').write_text(json.dumps(journal,indent=2)+'\n')
 def call(command,timeout,name):
  child=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
  journal[name+'_pid']=child.pid
  (out/'journal.json').write_text(json.dumps(journal,indent=2)+'\n')
  try:
   stdout,stderr=child.communicate(timeout=timeout)
  except subprocess.TimeoutExpired:
   # Only this controller's own process group. Never inspect/alter live user jobs.
   os.killpg(child.pid,signal.SIGKILL);stdout,stderr=child.communicate()
   (out/(name+'.log')).write_text(stdout+stderr)
   raise RuntimeError(name+' timed out; owned process group killed/reaped; no retry')
  (out/(name+'.log')).write_text(stdout+stderr)
  if child.returncode:raise RuntimeError(name+' failed: '+str(child.returncode))
 try:
  call(compile_cmd,30,'link')
  journal['binary_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest();journal['gpu_started']=True
  (out/'journal.json').write_text(json.dumps(journal,indent=2)+'\n')
  call(cmd,30,'device')
  journal['completed']=True
 except Exception as e:
  journal['error']=str(e);raise
 finally:
  journal['gpu_slot_released']=True;journal['live_child_processes']=[]
  journal['completed_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
  (out/'gpu-slot-release.json').write_text(json.dumps(journal,indent=2)+'\n')
  print('GPU SLOT RELEASED; child reaped; no retry. Evidence:',out,flush=True)
if __name__=='__main__':main()
