# SPDX-License-Identifier: GPL-3.0-or-later
# Authored Driver-API dispatch; no CPU tensor arithmetic or synthetic results.
def remote_cases(request, C, cu, upload, download, launch, free_all, scratch):
    import hashlib, json, struct, time
    def words_bytes(x): return struct.pack('<' + 'I' * len(x), *x)
    def digest(x): return hashlib.sha256(words_bytes(x)).hexdigest()
    def canonical(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    def fv(x): return struct.unpack('<f', struct.pack('<I', x))[0]
    class Intrinsics(C.Structure):
        _fields_ = [(name, C.c_float) for name in ('fx', 'fy', 'cx', 'cy')]
    if C.sizeof(Intrinsics) != 16 or C.alignment(Intrinsics) != 4:
        raise RuntimeError('Authored host Intrinsics ABI mismatch')
    if len(request['inputs']) > 256 or request['bounds']['repeats'] != 2:
        raise ValueError('Workload bound')
    guard, canary, tail = request['guards'], request['canary'], request['tail_words']
    runs, timings, peak = [], [], 0
    for repeat in range(2):
        results = []
        for inp in request['inputs']:
            begin = time.perf_counter(); c = dict(inp); n = c['height'] * c['width']
            if n > 4096 or c['applications'] not in (1, 2): raise ValueError('Case bound')
            buffers, owned = {}, 0
            def alloc(name, words):
                nonlocal owned, peak
                owned += 4 * (len(words) + 2 * len(guard)); peak = max(peak, owned)
                if owned > request['bounds']['maximum_owned_device_bytes']:
                    raise ValueError('Owned device payload budget')
                base = upload(guard + words + guard, C.c_uint32)
                ptr = C.c_uint64(base.value + 4 * len(guard))
                buffers[name] = (base, ptr, len(words)); return ptr
            def read(name):
                _, ptr, count = buffers[name]
                return download(ptr, count, C.c_uint32) if count else []
            def execute(name, groups, args):
                launch(name, groups, args)
                c['launches'].append(dict(kernel=name, groups=groups, threads=256))
            normal = alloc('normal', c['normal_bits']); depth = alloc('depth', c['depth_bits'])
            alpha = alloc('alpha', c['alpha_bits']); roi = alloc('roi', c['roi_bits'])
            gn = alloc('grad_normal', c['seed_normal_bits']); gd = alloc('grad_depth', c['seed_depth_bits'])
            ga = alloc('grad_alpha', c['seed_alpha_bits']); loss = alloc('loss', [canary])
            g = (n + 255) // 256; c['groups'] = g
            workspace = alloc('workspace', [canary] * (6 + 6 * g + tail))
            finals, partials = workspace, C.c_uint64(workspace.value + 24)
            if partials.value % 8: raise ValueError('Binary64 partial alignment')
            camera = Intrinsics(*(fv(c[key + '_bits']) for key in ('fx', 'fy', 'cx', 'cy')))
            c.update(launches=[], host_actions=[], kernel_executed=0, wrapper_skip=0,
                     stats_authority=0, finals_authority=0, gradient_authority=0, loss_authority=0,
                     stats_partial_words=[canary] * (6 * g), finals_bits=[canary] * 6)
            suffix = '_weighted' if c['weighted'] else '_unweighted'
            pixel_weight = roi if c['weighted'] else C.c_uint64(0)
            valid = n > 0 and c['dtype'] == 0 and c['route'] < 2
            if not valid:
                c['wrapper_skip'] = 1
                c['host_actions'].append('Authored metadata skip: no source kernel or original host/native refusal executed. Device outputs retain initialization/seeds.')
                c['first_grad_normal_bits'] = read('grad_normal')
                c['first_grad_depth_bits'] = read('grad_depth')
                c['first_grad_alpha_bits'] = read('grad_alpha')
            else:
                for application in range(c['applications']):
                    if c['route'] == 0:
                        execute('stats' + suffix, g, [normal, depth, alpha, pixel_weight, partials,
                            camera, C.c_int(c['width']), C.c_int(c['height']), C.c_int(g)])
                        c['stats_partial_words'] = read('workspace')[6:6 + 6 * g]
                        execute('finalize_stats', 1, [partials, finals, C.c_int(g), C.c_float(fv(c['weight_bits']))])
                        c['stats_authority'] = 1; c['finals_authority'] = 1
                    else:
                        baseline = c['frozen_from_index']
                        if baseline >= len(results) or results[baseline]['finals_authority'] != 1:
                            raise ValueError('Frozen finals require previous actual CUDA result in this repeat')
                        words = results[baseline]['finals_bits']
                        host = (C.c_uint32 * 6)(*words)
                        cu('cuMemcpyHtoD_v2', [C.c_uint64, C.c_void_p, C.c_size_t], finals, host, 24)
                        c['finals_authority'] = 2
                        c['host_actions'].append('Authored frozen experiment: exact same-repeat CUDA finals copied, other rendered normals zeroed in prepared input; source grad/loss kernels unchanged. Not original wrapper execution.')
                    c['finals_bits'] = read('workspace')[:6]
                    execute('grad' + suffix, g, [normal, depth, alpha, pixel_weight, gn, gd, ga,
                        finals, partials, camera, C.c_int(c['width']), C.c_int(c['height']), C.c_int(g)])
                    execute('finalize_loss', 1, [partials, finals, loss, C.c_int(g)])
                    if application == 0:
                        c['first_grad_normal_bits'] = read('grad_normal')
                        c['first_grad_depth_bits'] = read('grad_depth')
                        c['first_grad_alpha_bits'] = read('grad_alpha')
                    c['gradient_authority'] = 1; c['loss_authority'] = 1
            c['grad_normal_bits'] = read('grad_normal'); c['grad_depth_bits'] = read('grad_depth')
            c['grad_alpha_bits'] = read('grad_alpha'); c['loss_bits'] = read('loss')
            c['workspace_after_words'] = read('workspace')
            c['loss_partial_words'] = c['workspace_after_words'][6:6 + 6 * g]
            c['padding_words'] = c['workspace_after_words'][6 + 6 * g:]
            c['readonly_after'] = {name: read(name) for name in ('normal', 'depth', 'alpha', 'roi')}
            c['guards'] = {name: {'prefix': download(base, len(guard), C.c_uint32),
                'suffix': download(C.c_uint64(ptr.value + count * 4), len(guard), C.c_uint32)}
                for name, (base, ptr, count) in buffers.items()}
            c['device_payload_sha256'] = {name: digest(read(name)) for name in buffers}
            c['output_sha256'] = {field: digest(c[field]) for field in request['array_fields']}
            c['kernel_executed'] = int(bool(c['launches']))
            results.append(c)
            timings.append(dict(repeat=repeat + 1, case=c['name'], synchronized_host_seconds=time.perf_counter() - begin))
            free_all()
            (scratch / 'partial-observations.json').write_text(json.dumps(dict(completed_runs=runs, current_repeat=repeat + 1,
                current_cases=results), sort_keys=True, separators=(',', ':'), allow_nan=False))
        runs.append(results)
    hashes = [hashlib.sha256(canonical(run)).hexdigest() for run in runs]
    return dict(runs=runs, cases=len(request['inputs']), repeat_sha256=hashes, repeat_equal=hashes[0] == hashes[1],
                repeat_authority='Actual observed raw words. Atomic equality is measured, not required.', timings=timings,
                timing_scope='Synchronized host timing includes dispatch and transfers; not a CUDA-event benchmark',
                peak_owned_device_payload_bytes=peak)
