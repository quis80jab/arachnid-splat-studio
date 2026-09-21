#!/usr/bin/env python3
"""Strict log gate. Missing/skipped GPU work is failure, never a passing result."""
import json,re,statistics,hashlib
from pathlib import Path

def gpu_lines(path,kernel,count,prefix='CUMETAL_PROVENANCE'):
    text=path.read_text()
    assert 'FAIL' not in text and 'MISMATCH' not in text and 'PASS:' in text, str(path)
    lines=[s for s in text.splitlines() if s.startswith(prefix)]
    assert len(lines)==count,(path,len(lines),count)
    for s in lines:
        assert kernel in s and 'device=apple_gpu' in s and 'launch_success=true' in s,s
        assert 'cpu_fallback' not in s and 'device=cpu' not in s,s
        match=re.search(r'(?:gpu_)?duration_ns=(\d+)',s)
        assert match and int(match[1])>0,s
    return lines

def deprojection(path,direct=False):
    txt=path.read_text(); rows=[json.loads(s[7:]) for s in txt.splitlines() if s.startswith('RESULT ')]
    assert rows and all(r['failures']==0 and r['guard_failures']==0 for r in rows),str(path)
    lines=gpu_lines(path,'arachnid_deproject_direct' if direct else 'arachnid_deproject',10*len(rows),'DIRECT_METAL_PROVENANCE' if direct else 'CUMETAL_PROVENANCE')
    for j,row in enumerate(rows):
        durations=[int(re.search(r'(?:gpu_)?duration_ns=(\d+)',s)[1])/1e6 for s in lines[10*j:10*j+10]]
        row['gpu_median_ms']=statistics.median(durations[2:9])
        row['gpu_duration_ms_all_10']=durations
        row['gpu_launch_successes']=10
        row['log']=str(path)
    return rows

def collect(logdir,root,quick=False):
    vector=gpu_lines(logdir/'vector-run.log','vector_add',1)
    result={'schema':'arachnid.cumetal.experiment/v1','status':'pass','quick_rerun':quick,
      'upstream_commit':'a67d5d31f517e6d41558baf09a5ca23ff593eeb3',
      'vf64_submodule_commit':'729021777455da72db8809d9ef1269c677d88b3f',
      'vector_add':{'elements_checked':16384,'gpu_provenance':vector[0],'log':str(logdir/'vector-run.log')},
      'real_tank':{'cumetal':deprojection(logdir/'tank-cumetal-run.log'),
                   'direct_metal':deprojection(logdir/'tank-direct-run.log',True),
                   'fixture_metadata':json.loads((root/'artifacts/tank/metadata.json').read_text())}}
    if not quick:
        result['synthetic_deprojection']={'cumetal':deprojection(logdir/'deproject-run.log'),
                                         'direct_metal':deprojection(logdir/'direct-run.log',True)}
        text=(logdir/'reduction-run.log').read_text()
        reductions=[json.loads(s[len('REDUCTION_RESULT '):]) for s in text.splitlines() if s.startswith('REDUCTION_RESULT ')]
        assert len(reductions)==5 and all(r['failures']==0 for r in reductions)
        result['row_sum']={'cases':reductions,'provenance':gpu_lines(logdir/'reduction-run.log','arachnid_row_sum',5),'scope':'Bounded original row sum only; dyadic finite inputs, padded stride, partial lanes, shared memory and barriers. No NN/model/trainer claim.'}
        for a,b in zip(result['synthetic_deprojection']['cumetal'],result['synthetic_deprojection']['direct_metal']):
            assert a['case']==b['case']
            a['observed_gpu_time_ratio_to_direct']=a['gpu_median_ms']/b['gpu_median_ms']
    result['correctness_contract']={'oracle':'Independent scalar host algorithm, double camera arithmetic rounded to float32; loop vectorization disabled. GPU FMA contraction disabled.','valid_coordinates_tolerance':'abs(error) <= 2e-5 + 2e-6*abs(expected)','mask_invalid_output_and_tail_guards':'exact','synthetic_raw_inputs':'zero, negative, NaN, +/-infinity, 65535 sentinel, positive depths; affine-out-of-range values','raw_input_stride':'padded rows with poisoned padding','gpu_no_cpu_fallback':True}
    result['timing_caveats']=['Concurrent parent UI/engineering work on the same M1 Pro; load was not controlled. No saturation test or throughput claim.','Two warmups then seven resident dispatch/sync samples. GPU command-buffer timestamps taken from real completion logs.','Trace overhead is included in CuMetal wall timings; direct trace is written after its wall timer.','Copy roundtrip includes upload, launch/synchronize, and output copy; allocation, fixture generation and oracle are excluded. This is one sample per case.','Scalar CPU oracle is double precision and deliberately unvectorized, not an optimized production baseline.','No production speedup established; frame parsing, model inference, render, transport, camera registration, training and UI are excluded.']
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('logs',type=Path);p.add_argument('output',type=Path);p.add_argument('--quick',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parent
    r=collect(a.logs,root,a.quick);a.output.write_text(json.dumps(r,indent=2)+'\n');print('PASS: strict GPU and numerical log gates:',a.output)
