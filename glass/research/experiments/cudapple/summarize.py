#!/usr/bin/env python3
"""Collate recorded evidence; never convert demo exit status into correctness."""
import datetime, hashlib, json, pathlib, statistics
root=pathlib.Path(__file__).resolve().parent
def read(name): return json.loads((root/name).read_text())
native=read('native-results.json')
replay=read('latest-replay.json')
commands=[json.loads(line) for line in (root/'commands.jsonl').read_text().splitlines()]
by_label={row['label']:row for row in commands}
kernel_summary={}
for name in ['vectorAdd','depthAffine']:
    cases=[c for c in native['cases'] if c['kernel']==name]
    kernel_summary[name]={
        'case_count':len(cases),'elements_compared':sum(c['n'] for c in cases),
        'guard_elements_compared':sum(c['checked_guard_elements'] for c in cases),
        'bit_exact_elements':sum(c['bit_exact_elements'] for c in cases),
        'zero_invalid_inputs_checked':sum(c['zero_invalid_count'] for c in cases),
        'negative_invalid_inputs_checked':sum(c['negative_invalid_count'] for c in cases),
        'max_abs_error':max(c['max_abs_error'] for c in cases),
        'mismatches':sum(c['mismatches']+c['guard_mismatches']+c['invalid_output_mismatches'] for c in cases),
        'gpu_ms_min':min(c['gpu_ms'] for c in cases),'gpu_ms_median':statistics.median(c['gpu_ms'] for c in cases),
        'gpu_ms_max':max(c['gpu_ms'] for c in cases)}
hashes={}
for name in ['Probe.mm','kernels/depth_affine.cu','source/src/examples/vector_add.cu',
             'source/src/metal/mod.rs','source/src/parser/cuda_grammar.rs',
             'patches/swift-host-support.patch','generated/stock-vector/kernel.metal','generated/stock-depth/kernel.metal',
             'generated/patched-vector/kernel.metal','generated/patched-depth/kernel.metal']:
    hashes[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
result={
    'schema_version':1,'recorded_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'outcome':'native_translated_kernel_correctness_pass; upstream_demo_validation_invalid; general_CUDA_compatibility_blocked',
    'source':{'repository':'https://github.com/thomaschlt/CUDApple','commit':(root/'SOURCE_COMMIT.txt').read_text().strip(),
              'commit_date_utc':read('source-commit.json')['commit']['committer']['date'],
              'stock_binary':'bin/cudapple-stock','local_patch':'patches/swift-host-support.patch'},
    'device':native['device'],'os':native['os'],
    'stock_build':{'pass':True,'exit_code':by_label['stock-build']['exit_code'],'elapsed_seconds':by_label['stock-build']['elapsed_seconds'],'log':'logs/stock-build.log'},
    'stock_demos':{'vector_exit_code':by_label['stock-vector-run']['exit_code'],'depth_exit_code':by_label['stock-depth-run']['exit_code'],
                   'correctness_validated':False,'reason':'Both launch with dimension=0 and zero input/output arrays. Depth scale and bias bindings are omitted. No elementwise CPU comparison.',
                   'logs':['logs/stock-vector-run.log','logs/stock-depth-run.log'],
                   'local_host_patch_does_not_repair_demo_input_generation':True},
    'native_gpu':{'pass':native['pass'],'case_count':native['case_count'],'elements_compared':native['elements_compared'],
                  'guard_elements_compared':native['guard_elements_compared'],'mismatches':native['total_mismatches'],
                  'max_abs_error':native['max_abs_error'],'tolerance':native['tolerance'],'details':'native-results.json',
                  'shader_edited_by_hand':False,'handwritten_host_harness':'Probe.mm',
                  'vector_origin':'Unmodified upstream src/examples/vector_add.cu',
                  'depth_origin':'Original synthetic CUDA probe authored for this experiment; no LichtFeld code',
                  'cpu_oracle':native['cpu_oracle'],'per_kernel':kernel_summary,
                  'sizes':[0,1,17,255,256,257,1003,4099,65539],'threadgroup_sizes':[32,64,256],
                  'timing_interpretation':'Single correctness dispatches on a loaded workstation; not performance benchmarks'},
    'patched_swift_host':{'vector':read('swift-vector-results.json'),'depth':read('swift-depth-results.json'),
                         'shader_output_identical_to_stock':all(hashes[f'generated/stock-{k}/kernel.metal']==hashes[f'generated/patched-{k}/kernel.metal'] for k in ['vector','depth']),
                         'changes':['Bind Int32 and Float scalars','Reject unsupported scalar types instead of silently omitting bindings',
                                    'Bound debug reads for short buffers','Include Float parameters in generated calls','Return failure status from caught main errors'],
                         'scope':'3 host files; 26 insertions, 3 deletions; parser and Metal generator unchanged'},
    'confirmed_blockers':[
        {'input':'kernels/vector_const.cu','stage':'CUDA parser','exit_code':by_label['const-input-translation']['exit_code'],
         'error':'error at 3:27: expected one of ")", "float", "int", "void"','log':'logs/const-input-translation.log'},
        {'input':'kernels/vector_renamed_index.cu','stage':'Metal compiler after successful translation','exit_code':by_label['renamed-index-metal-compile']['exit_code'],
         'error':"use of undeclared identifier 'pixel'",'log':'logs/renamed-index-metal-compile.log'}],
    'reproduction':{'pass':replay['pass'],'script':'reproduce.py','clean_pin_archive_used':True,'offline_dependencies':True,
                    'details':str(pathlib.Path(replay['summary']).relative_to(root)),'transcript':'logs/reproduction-transcript.log'},
    'resource_controls':{'max_build_jobs':2,'nice_priority':10,'parallel_gpu_probes':False,
                         'downloaded_crate_bytes':sum(p.stat().st_size for p in (root/'cargo-home').rglob('*.crate')),
                         'global_installs':False,'toolchain_downloads':False,'nested_agents':False},
    'scope':{'all_writes_within_experiment':True,'production_app_modified':False,'LichtFeld_fork_modified':False,
             'trainer_integration_demonstrated':False,'real_capture_data_tested':False,'nan_inf_subnormal_semantics_tested':False},
    'sha256':hashes}
assert result['native_gpu']['pass'] and result['reproduction']['pass']
(root/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'outcome':result['outcome'],'native_cases':native['case_count'],'reproduction_pass':replay['pass']},indent=2))
