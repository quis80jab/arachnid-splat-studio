#!/usr/bin/env python3
"""CPU-only post-capture link/path/SPIR-V audit; no executable or device launch."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
NM='/opt/homebrew/opt/llvm/bin/llvm-nm'
OD='/opt/homebrew/opt/llvm/bin/llvm-objdump'
DIS='/opt/homebrew/bin/spirv-dis'
PARENT=Path('/Users/ben/dev/arachnid-lichtfeld')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def run(cmd):return subprocess.run(cmd,text=True,capture_output=True,check=True,timeout=30).stdout

def audit(out):
    if not out.resolve().is_relative_to(HERE):raise ValueError('Scope')
    out.mkdir(exist_ok=False)
    prepared=HERE/'prepared-v2';request=read(prepared/'request.json');release=read(prepared/'attempt/gpu-slot-release.json')
    assert release['request_sha256']==sha(prepared/'request.json')
    records={};inputs={};evidence={}
    for variant,binary in [('division_gather','parent-comparator'),('division_atomic','atomic-comparator')]:
        b=prepared/binary;assert sha(b)==request['inputs'][str(b)];inputs[str(b)]=sha(b)
        sym=run([NM,'--defined-only',str(b)]);(out/(binary+'-symbols.txt')).write_text(sym)
        rows=[]
        for line in sym.splitlines():
            m=re.match(r'([0-9a-f]+) ([A-Za-z]) (.+)',line)
            if m:rows.append((int(m[1],16),m[3]))
        rows.sort();entry={}
        for label,token in [('evaluate','normal_consistency10Foundation8evaluate'),('constructor','normal_consistency10FoundationC2'),('kernel','8Pipeline6kernel'),('dispatch','8Pipeline8dispatch'),('loader','loadSpirv')]:
            hits=[(addr,name)for addr,name in rows if token in name and not name.startswith('__ZZ')]
            assert len(hits)==1,(label,hits)
            addr,name=hits[0];stop=min(a for a,_ in rows if a>addr)
            asm=run([OD,'-d','--demangle','--start-address='+hex(addr),'--stop-address='+hex(stop),str(b)])
            (out/(binary+'-'+label+'.asm')).write_text(asm)
            entry[label]=dict(address=hex(addr),symbol=name,plan_transfer_calls=asm.count('<VulkanGSPipeline::planTransfer('))
            if label=='evaluate':
                calls=[line.strip()for line in asm.splitlines()if '\tbl\t'in line and ('planTransfer(' in line or 'operator()(' in line or 'Session::read('in line)]
                entry[label]['relevant_calls']=calls
                assert entry[label]['plan_transfer_calls']==(7 if variant=='division_atomic'else 5)
                if variant=='division_atomic':assert sum('planTransfer('in x for x in calls[:2])==2
        # Journal commands are the actual invoked executable/dir recorded by controller.
        for row in release['runs']:
            if row['variant']==variant:
                cmd=row['command'];assert cmd[0]==str(b)
                assert cmd[cmd.index('--shader-dir')+1]==str(prepared/variant)
        records[variant]=entry
        for file in sorted((prepared/variant).glob('*.spv')):
            assert sha(file)==request['inputs'][str(file)];inputs[str(file)]=sha(file)
            asm=run([DIS,str(file)])
            key=variant+'-'+file.stem
            if file.stem.endswith('gather'):(out/(key+'.spvasm')).write_text(asm)
            cas=asm.count('OpAtomicCompareExchange');atomicread=asm.count('OpAtomicIAdd')
            if file.stem.endswith('gather'):
                assert cas==(2 if variant=='division_atomic'else 0)
                assert 'OpEntryPoint GLCompute %normal_consistency_gather_main "main"'in asm
                if cas:
                    assert re.search(r'OpAccessChain .* %depth_out ',asm)
                    assert re.search(r'OpAccessChain .* %alpha_out ',asm)
                    assert 'OpDecorate %depth_out Binding 4'in asm and 'OpDecorate %alpha_out Binding 5'in asm
            evidence[key]=dict(sha256=sha(file),cas=cas,atomic_read=atomicread)
    for stage in ('stats','finalize','gradient','loss'):
        assert evidence['division_gather-normal_consistency_'+stage]['sha256']==evidence['division_atomic-normal_consistency_'+stage]['sha256']
    files=['src/training/vulkan/runtime.cpp','src/rendering/rasterizer/vulkan/src/gs_pipeline.cpp','tests/mac_normal_consistency_cuda_test.cpp']
    for rel in files:
        p=PARENT/rel
        if str(p) in request['inputs']:assert sha(p)==request['inputs'][str(p)]
        inputs[str(p)]=sha(p)
    runtime=(PARENT/files[0]).read_text();loader=(PARENT/files[1]).read_text();comparator=(PARENT/files[2]).read_text()
    assert 'nc::Foundation module(s,args.at("--shader-dir"))'in comparator
    assert 'createComputePipeline(*ptr, path.string())'in runtime and '*kernels_.at(name)'in runtime
    assert 'const auto spirv_code = loadSpirv(spirv_path)'in loader
    assert 'std::ifstream file(spirv_path, std::ios::binary | std::ios::ate)'in loader
    summary=dict(authority='Static CPU audit of exact executed binaries, admitted shader bytes, recorded commands, admitted runtime.cpp and current supporting loader source; no new GPU',
      request_sha256=sha(prepared/'request.json'),binary_foundation=records,shaders=evidence,
      source_loader_chain=['comparator --shader-dir argument','Foundation constructor dir/name.spv','Pipeline::kernel -> createComputePipeline(path.string())','loadSpirv direct binary ifstream, no basename fallback','Pipeline::dispatch -> kernels_.at(name)'],
      atomic_executable_contains_staged_private_seed_transfers=True,atomic_shader_contains_reachable_cas=True,
      dispatch_or_link_substitution_found=False,
      limitations=['gs_pipeline.cpp was not a prelaunch source admission; its linked archive and executable were admitted, and executable loader disassembly confirms direct ifstream. Current source is supporting evidence only.','No per-dispatch shader-module hash was logged by this unmodified comparator during execution. Static chain and prelaunch admission support CAS selection; they do not observe Metal compiler output or establish scheduling.','Identical outputs do not prove identical thread schedules.'],gpu_executed=False)
    save(out/'summary.json',summary)
    inputs.update({str(p):sha(p)for p in [Path(__file__),prepared/'request.json',prepared/'attempt/gpu-slot-release.json',prepared/'link-command.json',Path(NM).resolve(),Path(OD).resolve(),Path(DIS).resolve()]})
    save(out/'manifest.json',dict(inputs=inputs,files={p.name:sha(p)for p in out.iterdir()if p.is_file()}))
    print(json.dumps({k:v for k,v in summary.items()if k not in ('binary_foundation','shaders')},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);audit(p.parse_args().out)
