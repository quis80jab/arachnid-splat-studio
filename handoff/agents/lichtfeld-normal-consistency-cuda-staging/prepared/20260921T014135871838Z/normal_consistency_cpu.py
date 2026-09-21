"""Independent CPU-only objectives and arithmetic diagnostics; never CUDA evidence.

The geometric reference is evaluated in binary64 (or Decimal50 for independent
finite differences). The explicit FP32 diagnostic rounds every operation and
uses precise host sqrt/div followed by RNE+FTZ, NOT CUDA approximate operations
or FMA. Its scatter/gather order is declared, not an alleged atomic order.
"""
from decimal import Decimal, localcontext, InvalidOperation, DivisionByZero, Overflow
import itertools
import math
from normal_consistency_common import bits, value, f32


def ftz(x):
    x = f32(x)
    return math.copysign(0., x) if 0 < abs(x) < 2.**-126 else x


def divide(x, y):
    if y == 0:
        return math.nan if x == 0 or math.isnan(x) else math.copysign(math.inf, x * math.copysign(1, y))
    return x / y


class Arithmetic:
    def __init__(self, mode):
        self.mode = mode
    def cast(self, x):
        if self.mode == 'decimal': return x if isinstance(x, Decimal) else Decimal.from_float(float(x))
        return ftz(x) if self.mode.startswith('fp32') else float(x)
    def add(self, a, b): return self.cast(a + b)
    def sub(self, a, b): return self.cast(a - b)
    def mul(self, a, b): return self.cast(a * b)
    def div(self, a, b): return self.cast(a / b if self.mode == 'decimal' else divide(a, b))
    def sqrt(self, x): return self.cast(x.sqrt() if self.mode == 'decimal' else math.sqrt(x) if x >= 0 else math.nan)
    def dot(self, a, b): return self.add(self.add(self.mul(a[0], b[0]), self.mul(a[1], b[1])), self.mul(a[2], b[2]))
    def scale(self, a, b): return tuple(self.mul(x, b) for x in a)
    def minus(self, a, b): return tuple(self.sub(x, y) for x, y in zip(a, b))
    def cross(self, a, b):
        return tuple(self.sub(self.mul(a[j], b[k]), self.mul(a[k], b[j])) for j, k in ((1, 2), (2, 0), (0, 1)))


def geometry(c, depth, alpha, index, op):
    w = c['width']; x, y = index % w, index // w
    def ray(x, y):
        return (op.div(op.sub(op.add(op.cast(x), op.cast(.5)), op.cast(value(c['cx_bits']))), op.cast(value(c['fx_bits']))),
                op.div(op.sub(op.add(op.cast(y), op.cast(.5)), op.cast(value(c['cy_bits']))), op.cast(value(c['fy_bits']))), op.cast(1))
    nb = [index + 1, index - 1, index + w, index - w]
    rays = [ray(x + 1, y), ray(x - 1, y), ray(x, y + 1), ray(x, y - 1)]
    expected = [op.div(depth[j], alpha[j]) for j in nb]
    positions = [op.scale(r, e) for r, e in zip(rays, expected)]
    tx, ty = op.minus(positions[0], positions[1]), op.minus(positions[2], positions[3])
    cross = op.cross(tx, ty)
    norm = op.sqrt(op.dot(cross, cross))
    sign = op.cast(-1 if op.dot(cross, ray(x, y)) > 0 else 1)
    nd = op.scale(cross, op.div(sign, norm))
    return dict(neighbors=nb, rays=rays, expected=expected, tx=tx, ty=ty, cross=cross,
                norm=norm, sign=sign, nd=nd)


def _reference(c, mode, frozen_finals=None, frozen=None, perturbed=None):
    op = Arithmetic(mode); n = c['height'] * c['width']
    arrays = {name: [op.cast(value(v)) for v in c[name + '_bits']] for name in ('normal', 'depth', 'alpha')}
    if perturbed:
        arrays = {k: list(v) for k, v in arrays.items()}
        for (key, index), v in perturbed.items(): arrays[key][index] = op.cast(v)
    normal, depth, alpha = (arrays[k] for k in ('normal', 'depth', 'alpha'))
    # Membership on an independently constructed baseline; Float32 depth gates
    # and effective weights are intentional storage/threshold boundaries.
    def depth_valid(j):
        a, d = value(c['alpha_bits'][j]), value(c['depth_bits'][j])
        if not math.isfinite(a) or not math.isfinite(d) or a < .5: return False
        return not ftz(divide(max(d, 0), a)) < f32(1e-6)
    centers = []
    if frozen is None:
        for i in range(n):
            x, y = i % c['width'], i // c['width']
            if x == 0 or y == 0 or x + 1 == c['width'] or y + 1 == c['height'] or not depth_valid(i): continue
            nb = [i + 1, i - 1, i + c['width'], i - c['width']]
            ec = ftz(divide(value(c['depth_bits'][i]), value(c['alpha_bits'][i])))
            jump = ftz(f32(.05) * ec)
            if any(not depth_valid(j) or abs(ftz(ftz(divide(value(c['depth_bits'][j]), value(c['alpha_bits'][j]))) - ec)) > jump for j in nb): continue
            g = geometry(c, depth, alpha, i, op)
            if op.dot(g['cross'], g['cross']) < op.cast(f32(1e-24)): continue
            nr = tuple(normal[k * n + i] for k in range(3))
            if any(not math.isfinite(float(v)) for v in nr): continue
            nr_norm = op.sqrt(op.dot(nr, nr))
            if nr_norm < op.cast(f32(.1)): continue
            aw = value(c['alpha_bits'][i])
            if c['weighted']:
                weight = value(c['roi_bits'][i])
                aw = ftz(aw * ftz(weight)) if math.isfinite(weight) and weight > 0 else 0.
            if aw == 0: continue
            centers.append(dict(index=i, aw=op.cast(aw), sign=g['sign']))
    else:
        centers = [dict(index=x['index'], aw=op.cast(x['aw']), sign=op.cast(x['sign'])) for x in frozen['centers']]
    # Source statistics use binary64, even for the FP32 arithmetic model.
    stat_op = Arithmetic('decimal' if mode == 'decimal' else 'double')
    stats = [stat_op.cast(0) for _ in range(3)]
    groups = (n + 255) // 256
    stats_partials = [[stat_op.cast(0) for _ in range(groups)] for _ in range(3)]
    samples = []
    for center in centers:
        i = center['index']; g = geometry(c, depth, alpha, i, op)
        g['sign'] = center['sign']; g['nd'] = op.scale(g['cross'], op.div(g['sign'], g['norm']))
        nr = tuple(normal[k * n + i] for k in range(3)); nr_norm = op.sqrt(op.dot(nr, nr))
        nh = op.scale(nr, op.div(op.cast(1), nr_norm)); cosine = op.dot(g['nd'], nh)
        stats[0] += stat_op.cast(center['aw']); stats[1] += 1
        stats[2] += stat_op.cast(center['aw']) * stat_op.cast(cosine)
        group = i // 256
        for plane, v in enumerate((stat_op.cast(center['aw']), stat_op.cast(1), stat_op.cast(center['aw']) * stat_op.cast(cosine))):
            stats_partials[plane][group] += v
        samples.append((center, g, nr_norm, nh, cosine))
    valid = stats[1] >= 64 and stats[0] >= 16
    inv = stat_op.div(stat_op.cast(value(c['weight_bits'])), max(stats[0], stat_op.cast(1))) if valid else stat_op.cast(0)
    if mode.startswith('fp32'): inv = op.cast(inv)
    finals = [float(valid), float(stats[0]), float(stats[1]), float(stats[2] / stats[0]) if stats[0] > 0 else 0., float(inv)]
    if frozen_finals is not None:
        inv = op.cast(value(frozen_finals[4])); finals = list(map(value, frozen_finals[:5]))
    if frozen is not None:
        inv = op.cast(frozen['inv']); finals = list(frozen['finals'])
    loss_sum = stat_op.cast(0)
    loss_partials = [stat_op.cast(0) for _ in range(groups)]
    gn_terms = {}; depth_terms = [[] for _ in range(n)]; alpha_terms = [[] for _ in range(n)]
    for center, g, nr_norm, nh, cosine in samples:
        if inv == 0: continue
        i, aw = center['index'], center['aw']
        loss_sum += stat_op.cast(aw) * (stat_op.cast(1) - stat_op.cast(cosine))
        loss_partials[i // 256] += stat_op.cast(aw) * (stat_op.cast(1) - stat_op.cast(cosine))
        gw = op.mul(op.cast(inv), aw)
        gn = op.scale(op.minus(g['nd'], op.scale(nh, cosine)), op.div(-gw, nr_norm))
        for k in range(3): gn_terms[k * n + i] = gn[k]
        scale = op.div(op.mul(-gw, g['sign']), g['norm'])
        raw_adj = op.scale(op.minus(nh, op.scale(g['nd'], cosine)), scale)
        gx, gy = op.cross(g['ty'], raw_adj), op.cross(raw_adj, g['tx'])
        for j, (neighbor, ray, expected) in enumerate(zip(g['neighbors'], g['rays'], g['expected'])):
            ge = op.dot(gx if j < 2 else gy, ray)
            if j % 2: ge = -ge
            inv_a = op.div(op.cast(1), alpha[neighbor])
            depth_terms[neighbor].append((i, op.mul(ge, inv_a)))
            alpha_terms[neighbor].append((i, op.mul(op.mul(-ge, expected), inv_a)))
    if mode.startswith('fp32'):
        loss = op.mul(op.cast(inv), op.cast(loss_sum))
    else:
        loss = inv * loss_sum
    if mode == 'fp32_gather':
        for terms in (depth_terms, alpha_terms):
            for index, values in enumerate(terms):
                order = [index - 1, index + 1, index - c['width'], index + c['width']]
                values.sort(key=lambda pair: order.index(pair[0]))
    outputs = {}
    first = {}
    for name, count, terms in [('normal', 3 * n, gn_terms), ('depth', n, depth_terms), ('alpha', n, alpha_terms)]:
        result = [op.cast(value(b)) for b in c['seed_' + name + '_bits']]
        for application in range(c['applications']):
            if name == 'normal':
                for index, term in terms.items(): result[index] = op.add(result[index], term)
            else:
                for index in range(count):
                    values = terms[index]
                    for _, term in values: result[index] = op.add(result[index], term)
            if application == 0: first['first_grad_' + name + '_bits'] = [float(v) for v in result]
        outputs['grad_' + name + '_bits'] = [float(v) for v in result]
    outputs.update(first, loss_bits=[float(loss)], finals_bits=finals)
    if c['route'] == 0:
        outputs['stats_partial_words'] = [float(v) for plane in stats_partials for v in plane]
        outputs['loss_partial_words'] = [float(v) for v in loss_partials] + [float(v) for plane in stats_partials[1:] for v in plane]
    return dict(outputs=outputs, centers=centers, inv=inv, finals=finals,
                depth_terms=depth_terms, alpha_terms=alpha_terms,
                mathematical_objective=loss, stats=[float(x) for x in stats],
                authority='Independent CPU ' + mode + '; no CUDA execution or atomic scheduling claim')


def reference(c, mode='double', frozen_finals=None, frozen=None, perturbed=None):
    with localcontext() as ctx:
        ctx.prec = 50
        for signal in (InvalidOperation, DivisionByZero, Overflow): ctx.traps[signal] = False
        return _reference(c, mode, frozen_finals, frozen, perturbed)


def possible_orders(seed, contributions):
    """All <=4 Float32 serial-add orders; no claim to CUDA scheduling."""
    if len(contributions) > 4: raise ValueError('Neighbor order bound')
    rows = []
    for permutation in itertools.permutations(range(len(contributions))):
        total = value(seed)
        for i in permutation: total = ftz(total + value(contributions[i]))
        rows.append(dict(order=list(permutation), result_bits=bits(total)))
    return rows
