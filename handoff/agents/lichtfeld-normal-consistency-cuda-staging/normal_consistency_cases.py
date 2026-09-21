"""Authored deterministic inputs, never synthetic CUDA output fixtures."""
import copy
import math
from normal_consistency_common import META, NO_BASELINE, bits, canonical, f32, sha, value


def fixture(name, height=11, width=12, weighted=False, flat=False, seed=True):
    n = height * width
    c = {k: 0 for k in META}
    c.update(name=name, height=height, width=width, weighted=int(weighted),
             fx_bits=bits(20), fy_bits=bits(18), cx_bits=bits(4.8), cy_bits=bits(5.2),
             weight_bits=bits(.05), applications=1, frozen_from_index=NO_BASELINE,
             isolate_center=NO_BASELINE, groups=(n + 255) // 256,
             pattern='flat orthogonal' if flat else 'ordinary smooth sloped scene')
    normal = [0.] * (3 * n)
    depth, alpha, roi = [], [], []
    for i in range(n):
        a = .5 if flat else f32(f32(.6) + f32((i % 4) * f32(.05)))
        e = 2. if flat else f32(f32(2 + f32(f32(.003) * (i % width))) + f32(f32(.002) * (i // width)))
        depth.append(f32(e * a)); alpha.append(a)
        roi.append(.5 if flat else f32(f32(.6) + f32((i % 3) * f32(.2))))
        normal[i] = 1 if flat else f32(f32(.2) + f32((i % 7) * f32(.012)))
        normal[n + i] = 0 if flat else f32(f32(-.3) + f32((i % 5) * f32(.011)))
        normal[2 * n + i] = 0 if flat else f32(-.9)
    for key, vals in [('normal_bits', normal), ('depth_bits', depth), ('alpha_bits', alpha), ('roi_bits', roi)]:
        c[key] = list(map(bits, vals))
    for key, count, v in [('seed_normal_bits', 3 * n, .01), ('seed_depth_bits', n, -.02), ('seed_alpha_bits', n, .03)]:
        c[key] = [bits(v if seed else 0)] * count
        if count and seed:
            c[key][0] = bits(-0.)
    return c


def fixture_inputs():
    cases = []
    def add(c):
        cases.append(c)
        return c
    def clone(c, name):
        q = copy.deepcopy(c); q['name'] = name
        return q
    small = fixture('small_depth_exact_seeded', flat=True)
    small.update(fx_bits=bits(1), fy_bits=bits(1), cx_bits=0, cy_bits=0,
                 pattern='Exact coordinator case: 11x12 alpha=.5 D=.5e-6 normal=(1,0,0), seeds .01/-.02/.03 with pixel0 -0')
    small['depth_bits'] = [bits(.5e-6)] * 132
    add(small)
    zero = clone(small, 'small_depth_zero_seed')
    for key in ('seed_normal_bits', 'seed_depth_bits', 'seed_alpha_bits'):
        zero[key] = [0] * len(zero[key])
    add(zero)
    twice = clone(small, 'small_depth_seeded_two_applications'); twice['applications'] = 2; add(twice)
    # Same exact kernel/template, but only one rendered normal passes norm gate.
    # Baseline finals are copied from actual CUDA within the SAME repeat. This
    # is authored frozen-state control, not the original full-wrapper route.
    for center in (13, 15, 2, 26):
        c = clone(zero, 'small_depth_isolated_center_' + str(center))
        c.update(route=1, frozen_from_index=0, isolate_center=center,
                 pattern='Authored frozen-finals experiment: only this center normal remains nonzero; unchanged gradient/loss kernels')
        c['normal_bits'] = [0] * 396; c['normal_bits'][center] = bits(1); add(c)
    for delta in (-1, 1, 2, 8, 64):
        c = clone(small, 'small_depth_all_ulp_' + str(delta))
        c['depth_bits'] = [bits(.5e-6) + delta] * 132; add(c)
    for factor in (1.0001, 1.01, 1.05, 2., 16., 1024.):
        c = clone(small, 'small_depth_factor_' + str(factor))
        c['depth_bits'] = [bits(f32(.5e-6) * factor)] * 132; add(c)
    for key, vals in [('fx_bits', [bits(1)-1, bits(1)+1, bits(.5), bits(2)]),
                      ('fy_bits', [bits(1)-1, bits(1)+1, bits(.5), bits(2)]),
                      ('cx_bits', [bits(.001), bits(.5), bits(6)]),
                      ('cy_bits', [bits(.001), bits(.5), bits(5.5)])]:
        for word in vals:
            c = clone(small, 'small_' + key + '_' + str(word)); c[key] = word; add(c)
    for index in (14, 65):
        for delta in (-1, 1, 64):
            c = clone(small, 'small_single_depth_' + str(index) + '_' + str(delta))
            c['depth_bits'][index] += delta; add(c)
    for roi in (False, True):
        for h, w in ((1, 1), (3, 3), (9, 10), (10, 10), (11, 12), (15, 17), (16, 16), (1, 257), (17, 19), (32, 33)):
            add(fixture('ordinary_w' + str(int(roi)) + '_' + str(h) + 'x' + str(w), h, w, roi))
    ordinary = fixture('ordinary_zero_seed', weighted=True, seed=False); add(ordinary)
    c = fixture('ordinary_seeded_two_applications', weighted=True); c['applications'] = 2; add(c)
    threshold = fixture('inclusive_count64_weight16', 10, 10, True, True); add(threshold)
    c = clone(threshold, 'weight_just_below16_rounds16'); c['roi_bits'][11] -= 1; add(c)
    c = clone(threshold, 'weight_just_above16'); c['roi_bits'][11] += 1; add(c)
    c = clone(threshold, 'count63'); c['normal_bits'][11] = 0; add(c)
    c = fixture('count65', 7, 15, False, True); add(c)
    for weight in (0., -.05):
        c = fixture('loss_weight_' + str(weight)); c['weight_bits'] = bits(weight); add(c)
    for normal in (-1., 1.):
        c = fixture('flat_normal_z_' + str(normal), flat=True)
        c['normal_bits'] = [0] * 264 + [bits(normal)] * 132; add(c)
    for field in ('normal_bits', 'depth_bits', 'alpha_bits', 'roi_bits'):
        for label, word in [('nan', 0x7fc12345), ('posinf', 0x7f800000), ('neginf', 0xff800000)]:
            c = fixture(field + '_' + label, weighted=True, flat=True); c[field][65] = word; add(c)
    for a in (0, bits(.5)-1, bits(.5), bits(.5)+1):
        c = fixture('alpha_boundary_' + str(a), flat=True); c['alpha_bits'][65] = a; add(c)
    for word in (bits(-1.), 0, bits(.5e-6)-1, bits(.5e-6)):
        c = fixture('depth_boundary_' + str(word), flat=True); c['depth_bits'][65] = word; add(c)
    for word in (bits(.1)-1, bits(.1), bits(.1)+1):
        c = fixture('normal_norm_boundary_' + str(word), flat=True); c['normal_bits'][65] = word; add(c)
    for word in (bits(10.5)-1, bits(10.5), bits(10.5)+1):
        c = fixture('jump_boundary_' + str(word), flat=True); c['depth_bits'] = [bits(10)] * 132
        c['depth_bits'][65] = word; add(c)
    for name, word in [('zero', 0), ('negative', bits(-1)), ('subnormal', 1), ('minnormal', 0x00800000), ('soft', bits(.25)), ('over_one', bits(2))]:
        c = fixture('all_roi_' + name, weighted=True, flat=True); c['roi_bits'] = [word] * 132; add(c)
    c = fixture('roi_center_excluded_receiver_live', weighted=True); c['roi_bits'][65] = 0; add(c)
    c = fixture('roi_border_zero_receivers_live', weighted=True)
    for i in range(132):
        if i % 12 in (0, 11) or i // 12 in (0, 10): c['roi_bits'][i] = 0
    add(c)
    for label, fx in [('cross_below_floor', 20.), ('cross_boundary_near', 2.), ('cross_valid', 1.)]:
        c = clone(small, label); c['fx_bits'] = c['fy_bits'] = bits(fx); add(c)
    for field in ('fx_bits', 'weight_bits'):
        for label, word in [('zero', 0), ('nan', 0x7fc12345), ('infinity', 0x7f800000)]:
            c = fixture('diagnostic_' + field + '_' + label, flat=True); c[field] = word; add(c)
    c = fixture('finite_huge_depth', flat=True); c['depth_bits'] = [0x7f7fffff] * 132; add(c)
    c = fixture('finite_huge_normal', flat=True); c['normal_bits'] = [0x7f7fffff] * 396; add(c)
    # These are metadata-only host skips, with initialized device canaries and
    # seeds; not observed source-wrapper or native refusals.
    for name, h, w, dtype in [('empty_0x0', 0, 0, 0), ('empty_0x7', 0, 7, 0),
                             ('unsupported_uint8', 3, 3, 1), ('unsupported_half', 3, 3, 2),
                             ('unsupported_layout', 3, 3, 0)]:
        c = fixture(name, h, w); c.update(route=2, dtype=dtype); add(c)
    assert len(cases) <= 256 and len({c['name'] for c in cases}) == len(cases)
    for c in cases:
        c['input_sha256'] = sha(canonical(c))
    return cases
