#!/usr/bin/env python3
"""Independent syntax/shader/CPU/sanitizer checks, no GPU or remote operations."""
from pathlib import Path
import hashlib,json,re,shlex,subprocess
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'validation';OUT.mkdir(exist_ok=True)
commands=[]
def run(name,args):
 args=list(map(str,args));r=subprocess.run(args,cwd=ROOT,text=True,capture_output=True)
 (OUT/(name+'.log')).write_text(r.stdout+r.stderr);commands.append(dict(name=name,args=args,exit=r.returncode))
 print(name,r.returncode,r.stdout[:1500],r.stderr[:1500],flush=True)
 if r.returncode:raise RuntimeError(name)
 return r.stdout
cc='/opt/homebrew/opt/llvm/bin/clang++'
linker='/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld'
flags=[cc,'-std=c++23','-O2','-Wall','-Wextra','-Werror','-fno-fast-math','-ffp-contract=off','--ld-path='+linker]
for sanit in (False,True):
 name='rounding-cpu'+('-sanitized' if sanit else '')
 run(name+'-compile',flags+(['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanit else [])+['test_rounding_cpu.cpp','-o',OUT/name])
 for rep in (1,2):
  p=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')/f'fixtures-run-{rep}.bin';h=14695981039346656037
  for b in p.read_bytes():h=((h^b)*1099511628211)&((1<<64)-1)
  run(name+f'-repeat-{rep}',[OUT/name,p,str(h)])
run('python-tests',['python3','-m','unittest','-v','test_rounding_evidence'])
# Read-only compiler context for syntax; never execute any central build command.
db=json.loads(Path('/Users/ben/work/lichtfeld-local-build/training/compile_commands.json').read_text());e=next(e for e in db if e['file'].endswith('/regularization.cpp'))
a=shlex.split(e['command']);syntax=[];i=1
while i<len(a):
 if a[i]=='-o':i+=2;continue
 if a[i] not in ('-c',e['file']):syntax.append(a[i].replace('\\"','"'))
 i+=1
run('apple-probe-syntax',[a[0],*syntax,'-I'+str(ROOT),'-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-fsyntax-only','mac_normal_consistency_rounding_probe.cpp'])
slang='/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc'
base=[slang,'-stage','compute','-target','spirv','-O','-fp-mode','precise','-line-directive-mode','none']
artifacts=[]
for module in ('normal_consistency','normal_prior_depth'):
 for pass_id,stage in enumerate(('stats','finalize','gradient','loss','gather','probe')):
  if module=='normal_prior_depth' and stage=='probe':continue
  dest=OUT/'candidate'/(module+'_'+stage+'.spv');dest.parent.mkdir(exist_ok=True)
  run(module+'-'+stage,base+[ROOT/(module+'.slang'),'-entry',module+'_'+stage+'_main','-D'+module.upper()+'_PASS='+str(pass_id),'-o',dest])
  run(module+'-'+stage+'-val',['/opt/homebrew/bin/spirv-val',dest])
  dis=subprocess.check_output(['/opt/homebrew/bin/spirv-dis',dest],text=True);dest.with_suffix('.spvasm').write_text(dis)
  fm=len(re.findall(r'\bFma\b',dis));
  if stage in ('stats','gradient'):assert fm==6,(module,stage,fm)
  assert 'OpTypeFloat 64' not in dis
  artifacts.append(dict(path=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),explicit_fma_count=fm,capabilities=re.findall(r'OpCapability (\w+)',dis)))
for baseline in (0,1):
 name='rounding_probe_'+('baseline' if baseline else 'candidate');dest=OUT/(name+'.spv')
 run(name,base+[ROOT/'normal_consistency_rounding_probe.slang','-entry','normal_consistency_rounding_probe_main','-DROUNDING_BASELINE='+str(baseline),'-o',dest])
 run(name+'-val',['/opt/homebrew/bin/spirv-val',dest])
 dis=subprocess.check_output(['/opt/homebrew/bin/spirv-dis',dest],text=True);dest.with_suffix('.spvasm').write_text(dis)
 assert len(re.findall(r'\bFma\b',dis))==(0 if baseline else 6)
 artifacts.append(dict(path=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),explicit_fma_count=len(re.findall(r'\bFma\b',dis))))
(OUT/'offline-verification.json').write_text(json.dumps(dict(gpu_executed=False,remote_executed=False,central_build_executed=False,commands=commands,artifacts=artifacts),indent=2)+'\n')
print('PASS offline verification; no GPU execution')
