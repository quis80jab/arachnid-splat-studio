#!/usr/bin/env python3
"""Read-only source/PTX/frozen result analysis; only writes new staging evidence."""
from arithmetic_model import *
import collections,hashlib,re
ptx=(CAPTURE/'compiled.ptx').read_text()
c=next(x for x in json.loads((CAPTURE/'run-1.json').read_text()) if x['name']=='small_depth_exact_seeded')
source=value(c['grad_depth_bits'][14]);mathematical=value(c['seed_depth_bits'][14]);sr=5e-7+1e-4*abs(source);mr=5e-7+1e-4*abs(mathematical)
report=dict(authority='Static PTX/source and offline CPU evidence, NO NEW GPU execution',
 captured_ptx_sha256=hashlib.sha256((CAPTURE/'compiled.ptx').read_bytes()).hexdigest(),
 captured_cubin_sha256=hashlib.sha256((CAPTURE/'compiled.cubin').read_bytes()).hexdigest(),
 opcode_counts=collections.Counter(re.findall(r'^\s*((?:fma|mul|add|sub|div|sqrt|rcp|atom)\.[\w.]+)\s',ptx,re.M)),
 source_windows_release_fast_math=True,source_other_release_fast_math=True,
 important_ranges={'geometry_grad_unweighted':[1155,1241],'normalization_and_normal_seed_fma':[1343,1441],'adjoints_dot_reciprocal_atomic':[1497,1553],'geometry_stats_unweighted':[3030,3150]},
 contraction={'observed_ptx':'tangent mul.ftz.f32 then sub.ftz.f32 without explicit .rn; backend contraction remains possible. Other dot/seed expressions explicitly use fma.rn.ftz.f32.',
 'sass_disassembly_performed':False,'proof_limit':'24 isolated depth/alpha words per repeat match generic positive-product fusion exactly. Arithmetic evidence, not a full SASS instruction trace.'},
 policy_conflict={'case':c['name'],'field':'depth','index':14,'actual_cuda_bits':bits(source),'actual_cuda_value':source,'mathematical_seed_bits':bits(mathematical),'mathematical_value':mathematical,
 'cuda_allowed_interval':[source-sr,source+sr],'mathematical_allowed_interval':[mathematical-mr,mathematical+mr],'interval_gap':(mathematical-mr)-(source+sr),'both_fixed_criteria_satisfiable':False,'no_criteria_changed':True},
 unresolved=['PTX approximate FTZ division/reciprocal/sqrt target-specific rounding is not defined by host RN division.',
 'CUDA float atomic order can move tiny cancellation results outside fixed tolerances; deterministic gather is a different serial order.',
 'Original mathematical and actual CUDA fixed bounds are disjoint for depth[14]; no output can pass both unchanged criteria.'])
(ROOT/'validation/static-diagnosis.json').write_text(json.dumps(report,indent=2)+'\n')
print('Static analysis complete; no GPU or tolerance changes')
