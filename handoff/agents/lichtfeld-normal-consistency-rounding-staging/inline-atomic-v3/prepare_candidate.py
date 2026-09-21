#!/usr/bin/env python3
"""Create staged source candidate from immutable executed CAS variant; no run."""
import difflib,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;OLD=R/'source-ops-v2/atomic-candidate-v2';OUT=H/'candidate'
OUT.mkdir(exist_ok=False)
for name in ('normal_loss_soft64.slangh','normal_depth_tangent.slangh'):shutil.copyfile(OLD/name,OUT/name)
s=(OLD/'normal_consistency.slang').read_text()
functions=s[s.index('void source_atomic_depth_add'):s.index('[shader("compute")][numthreads(256,1,1)]\nvoid normal_consistency_gather_main')]
# CAS functions move verbatim: no arithmetic helper, seed or tolerance changes.
start=s.index('#elif NORMAL_CONSISTENCY_PASS == 4\n// Pinned')
s=s[:start]+'''#elif NORMAL_CONSISTENCY_PASS == 4
// ABI entry retained as a finite-seed validation pass. Depth/alpha accumulation
// now occurs in gradient_main, alongside its source-center arithmetic.
[shader("compute")][numthreads(256,1,1)]
void normal_consistency_gather_main(uint3 id:SV_DispatchThreadID){
    for(uint p=id.x;p<pc.pixels;p+=pc.groups*256){
        checked(asfloat(depth_seed[p]));checked(asfloat(alpha_seed[p]));
    }
}
#endif
#endif
'''
s=s.replace('[[vk::binding(10,0)]] RWByteAddressBuffer invalid;','''[[vk::binding(10,0)]] RWByteAddressBuffer invalid;
[[vk::binding(11,0)]] RWStructuredBuffer<uint> depth_out;
[[vk::binding(12,0)]] RWStructuredBuffer<uint> alpha_out;''',1)
needle='#elif NORMAL_CONSISTENCY_PASS == 2\n[shader'
assert s.count(needle)==1
s=s.replace(needle,'''#elif NORMAL_CONSISTENCY_PASS == 2
// Pinned normal_consistency_loss.cu:387-414 calls neighbor atomic adds in the
// SAME source-center gradient loop, before block reduction. Separate-pass CAS
// was an experiment, not a CUDA schedule replica. Co-location restores this
// ordering without claiming NVIDIA/Apple inter-thread scheduling equivalence.
// CAS helpers below are byte-identical to the executed source-ops-v2 candidate.
'''+functions+'[shader',1)
old='''            for(uint j=0;j<4;++j){float ia=divv(1,s.a[j]);
                contributions[(2*j)*pc.pixels+p]=mul(ge[j],ia);
                contributions[(2*j+1)*pc.pixels+p]=mul(mul(-ge[j],s.e[j]),ia);
            }'''
new='''            uint receivers[4]={p+1,p-1,p+pc.width,p-pc.width};
            for(uint j=0;j<4;++j){float ia=divv(1,s.a[j]);
                float gd=mul(ge[j],ia);
                contributions[(2*j)*pc.pixels+p]=gd;
                source_atomic_depth_add(receivers[j],gd);
                float ga=mul(mul(-ge[j],s.e[j]),ia);
                contributions[(2*j+1)*pc.pixels+p]=ga;
                source_atomic_alpha_add(receivers[j],ga);
            }'''
assert s.count(old)==1;s=s.replace(old,new)
(OUT/'normal_consistency.slang').write_text(s)
c=(OLD/'normal_consistency.cpp').read_text();assert c.count('{"normal_consistency_gradient",11}')==1
c=c.replace('{"normal_consistency_gradient",11}','{"normal_consistency_gradient",13}')
a='rd(out.normal),wr(normal),wr(contributions),wr(active),wr(partials),rw(status)'
assert c.count(a)==1;c=c.replace(a,a+',rw(depth),rw(alpha)')
(OUT/'normal_consistency.cpp').write_text(c)
patch=''.join(''.join(difflib.unified_diff((OLD/n).read_text().splitlines(True),(OUT/n).read_text().splitlines(True),fromfile='executed-source-ops-v2/'+n,tofile='inline-atomic-v3/'+n))for n in ('normal_consistency.cpp','normal_consistency.slang'))
(H/'incremental.patch').write_text(patch)
manifest=dict(source_pin='02f40876803a2cfb78c9602be2dc05a4e433280f',authority='Unexecuted source-operation candidate; no CUDA scheduling equivalence claim',gpu_executed=False,request_sealed=False,
 inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [Path(__file__),*sorted(OLD.iterdir()),R/'source-evidence/pinned/src/training/kernels/normal_consistency_loss.cu']},
 outputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [*sorted(OUT.iterdir()),H/'incremental.patch']})
(H/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Prepared staged inline CAS source; no binary run or request sealed.')
