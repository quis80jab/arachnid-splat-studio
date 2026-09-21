#!/usr/bin/env python3
"""CPU/static only. All generated binaries, logs and scratch stay in this stage."""
from pathlib import Path
import datetime, hashlib, json, os, shlex, subprocess, sys, tempfile
root=Path(__file__).resolve().parent
fork=Path('/Users/ben/dev/arachnid-lichtfeld')
run=root/'verification'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
run.mkdir()
records=[]
def cmd(name,args,env=None):
 r=subprocess.run([str(x) for x in args],cwd=root,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
 (run/(name+'.log')).write_text(r.stdout)
 records.append(dict(name=name,command=[str(x) for x in args],exit=r.returncode))
 (run/'results.json').write_text(json.dumps(dict(gpu=False,remote=False,centralBuild=False,commands=records),indent=2)+'\n')
 print(name,r.returncode,r.stdout[-1800:],flush=True)
 if r.returncode: raise SystemExit(r.returncode)
cmd('generate-patch',[sys.executable,root/'make_patch.py'])
compiler='/opt/homebrew/opt/llvm/bin/clang++'
sdk='/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk'
common=[compiler,'-std=c++23','-Wall','-Wextra','-Werror','-ffp-contract=off','-isysroot',sdk,'-isystem','/opt/homebrew/include','-I'+str(root/'new/src')]
source=[root/'new/src/training/vulkan/masked_cli.cpp',root/'new/tests/mac_masked_cli_test.cpp']
link='--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld'
for sanitized in (False,True):
 suffix='sanitized' if sanitized else 'strict'
 flags=['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else ['-O2']
 binary=run/('masked-cli-'+suffix)
 cmd('compile-'+suffix,common+flags+[link]+source+['-o',binary])
 scratch=run/('scratch-'+suffix);scratch.mkdir()
 env=dict(os.environ,ASAN_OPTIONS='detect_leaks=0:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
 cmd('test-'+suffix,[binary,root/'new/tests/fixtures/mac_masked_cli',scratch],env)
# Reuse only the include/define flags from the existing compile database.
# No CMake, no native linking or execution, no source/build output in the fork.
db=json.loads(Path('/Users/ben/work/lichtfeld-local-build/training/compile_commands.json').read_text())
args=shlex.split(next(x['command'] for x in db if x['file'].endswith('/training/vulkan/train_main.cpp')))
args=args[:args.index('-o')]
args += ['-Wall','-Wextra','-Werror','-Wno-missing-field-initializers','-Wno-unused-function',
 '-isysroot',sdk,'-I'+str(fork/'src/training/vulkan'),'-I'+str(root/'new/src/training/vulkan'),'-fsyntax-only',str(root/'candidate/src/training/vulkan/train_main.cpp')]
cmd('trainer-strict-syntax',args)
# Patch applicability in a private scratch tree only (also tests new destinations).
patchroot=run/'apply-tree';(patchroot/'src/training/vulkan').mkdir(parents=True)
(patchroot/'src/training/vulkan/train_main.cpp').write_bytes((root/'base/train_main.cpp').read_bytes())
cmd('patch-check',['git','apply','--check','--unsafe-paths','--directory='+str(patchroot),root/'patches/masked-cli.patch'])
# Verify the fork files used as evidence have not changed during this run.
expected=json.loads((root/'BASE-SHA256.json').read_text())
drift=[p for p,d in expected.items() if hashlib.sha256((fork/p).read_bytes()).hexdigest()!=d]
(run/'base-recheck.json').write_text(json.dumps({'changedSinceReview':drift},indent=2)+'\n')
print('Base recheck:',drift,'Evidence:',run,flush=True)
