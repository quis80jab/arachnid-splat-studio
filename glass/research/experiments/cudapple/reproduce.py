#!/usr/bin/env python3
"""Rebuild pinned stock + patched host in fresh local copies and repeat probes.

Uses installed Cargo/Xcode; dependency resolution is offline. No global installs.
All outputs stay below this script's directory. Run: python3 reproduce.py
"""
import datetime, hashlib, json, os, pathlib, shutil, subprocess, sys, tarfile
ROOT=pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
PIN='59f87574dbb25de95b5c02122a72edc86baa0b37'
assert (ROOT/'SOURCE_COMMIT.txt').read_text().strip()==PIN
replay=ROOT/'replays'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
replay.mkdir(parents=True,exist_ok=False)
def run(label,timeout,*args,expected=0):
    result=subprocess.run([sys.executable,str(ROOT/'run_logged.py'),'replay-'+label,str(timeout),*map(str,args)])
    if result.returncode != expected:
        raise RuntimeError(f'{label}: expected {expected}, got {result.returncode}')
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
run('archive',20,'git','-C',ROOT/'source','archive','--format=tar','-o',replay/'source.tar',PIN)
stock=replay/'stock-source'; stock.mkdir()
with tarfile.open(replay/'source.tar') as archive: archive.extractall(stock,filter='data')
patched=replay/'patched-source'; shutil.copytree(stock,patched)
run('stock-build',120,'nice','-n','10','cargo','build','--locked','--offline','-j','2','--manifest-path',stock/'Cargo.toml')
stock_binary=replay/'cudapple-stock'; shutil.copy2(ROOT/'target/debug/cudapple',stock_binary)
for name,cu in [('vector',stock/'src/examples/vector_add.cu'),('depth',ROOT/'kernels/depth_affine.cu')]:
    run('stock-'+name,60,'nice','-n','10',stock_binary,'-i',cu,'-d',replay/('stock-'+name),'--run','-v')
run('probe-build',60,'nice','-n','10','xcrun','clang++','-std=c++17','-O2','-ffp-contract=off','-fobjc-arc','-framework','Metal','-framework','Foundation',ROOT/'Probe.mm','-o',replay/'Probe')
assert sha(stock/'src/examples/vector_add.cu')==sha(ROOT/'source/src/examples/vector_add.cu')
run('native',60,replay/'Probe',replay/'stock-vector/kernel.metal',replay/'stock-depth/kernel.metal',replay/'native-results.json')
run('host-patch',20,'git','-C',patched,'apply',ROOT/'patches/swift-host-support.patch')
run('host-build',120,'nice','-n','10','cargo','build','--locked','--offline','-j','2','--manifest-path',patched/'Cargo.toml')
for name,cu in [('vector',stock/'src/examples/vector_add.cu'),('depth',ROOT/'kernels/depth_affine.cu')]:
    output=replay/('patched-'+name)
    run('patched-'+name,20,ROOT/'target/debug/cudapple','-i',cu,'-d',output)
    assert sha(output/'kernel.metal')==sha(replay/('stock-'+name)/'kernel.metal')
    assert sha(output/'kernel.metal')==sha(ROOT/'generated'/('stock-'+name)/'kernel.metal')
    run('swift-'+name+'-build',60,'nice','-n','10','xcrun','swiftc','-j','2',output/'MetalKernelRunner.swift',ROOT/'support'/name/'main.swift','-o',output/'probe')
    run('swift-'+name,30,output/'probe',replay/('swift-'+name+'-results.json'))
run('const-limit',20,stock_binary,'-i',ROOT/'kernels/vector_const.cu','-d',replay/'const-input',expected=1)
run('rename-translation',20,stock_binary,'-i',ROOT/'kernels/vector_renamed_index.cu','-d',replay/'renamed-index')
run('rename-limit',30,'xcrun','-sdk','macosx','metal','-c',replay/'renamed-index/kernel.metal','-o',replay/'renamed-index/kernel.air',expected=1)
summary={'pass':True,'source_commit':PIN,'replay_directory':str(replay),
         'shader_hashes_identical_to_original_probe':True,'host_patch_applies_to_clean_pin':True,
         'native':json.loads((replay/'native-results.json').read_text()),
         'swift_vector':json.loads((replay/'swift-vector-results.json').read_text()),
         'swift_depth':json.loads((replay/'swift-depth-results.json').read_text())}
assert summary['native']['pass'] and summary['swift_vector']['pass'] and summary['swift_depth']['pass']
(replay/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(ROOT/'latest-replay.json').write_text(json.dumps({'pass':True,'summary':str(replay/'summary.json')},indent=2)+'\n')
print(f'REPRODUCTION PASSED: {replay}/summary.json')
