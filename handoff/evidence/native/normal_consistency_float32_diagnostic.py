"""Host-only reproduction of the tiny-depth rounding hypothesis; never training.

Prints eight receiver values to compare with the retained GPU failure log.
This models independent binary32 round points and deterministic gather. It is
not actual CUDA evidence and does not change or waive the failed native gate.
"""
import json
import math
import struct


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def add(a, b):
    return f32(f32(a) + f32(b))


def mul(a, b):
    return f32(f32(a) * f32(b))


def div(a, b):
    return f32(f32(a) / f32(b))


def subtract(a, b):
    return tuple(add(x, -y) for x, y in zip(a, b))


def scale(a, b):
    return tuple(mul(x, b) for x in a)


def dot(a, b):
    return add(add(mul(a[0], b[0]), mul(a[1], b[1])), mul(a[2], b[2]))


def cross(a, b):
    return (add(mul(a[1], b[2]), -mul(a[2], b[1])),
            add(mul(a[2], b[0]), -mul(a[0], b[2])),
            add(mul(a[0], b[1]), -mul(a[1], b[0])))


def ray(x, y):
    return f32(x + .5), f32(y + .5), f32(1)


def contributions(x, y):
    alpha = f32(.5)
    depth = div(f32(.5e-6), alpha)
    weight = mul(f32(f32(.05) / 45), alpha)
    tx = subtract(scale(ray(x + 1, y), depth), scale(ray(x - 1, y), depth))
    ty = subtract(scale(ray(x, y + 1), depth), scale(ray(x, y - 1), depth))
    raw = cross(tx, ty)
    length = f32(math.sqrt(dot(raw, raw)))
    sign = f32(-1 if dot(raw, ray(x, y)) > 0 else 1)
    normal_depth = scale(raw, div(sign, length))
    normal_rendered = f32(1), f32(0), f32(0)
    cosine = dot(normal_depth, normal_rendered)
    gradient = scale(subtract(normal_rendered, scale(normal_depth, cosine)),
                     div(mul(-weight, sign), length))
    gx, gy = cross(ty, gradient), cross(gradient, tx)
    expected_depth_adjoints = (dot(gx, ray(x + 1, y)), -dot(gx, ray(x - 1, y)),
                               dot(gy, ray(x, y + 1)), -dot(gy, ray(x, y - 1)))
    return [mul(g, div(1, alpha)) for g in expected_depth_adjoints]


def evaluate():
    rows = []
    height, width = 11, 12
    for pixel in (14, 63, 64, 65, 66, 67, 68, 69):
        x, y = pixel % width, pixel // width
        value, terms = f32(-.02), []
        for slot, (cx, cy) in enumerate(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))):
            if cx <= 0 or cy <= 0 or cx >= width - 1 or cy >= height - 1:
                continue
            term = contributions(cx, cy)[slot]
            terms.append(term)
            value = add(value, term)
        rows.append({'pixel': pixel, 'float32DepthGradient': value, 'float32Bits': bits(value),
                     'referenceInteriorGradient': f32(-.02), 'neighborContributions': terms,
                     'sumAbsoluteContributions': sum(abs(t) for t in terms)})
    return rows


if __name__ == '__main__':
    print(json.dumps(evaluate(), indent=2))
