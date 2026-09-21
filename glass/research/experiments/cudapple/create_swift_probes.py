#!/usr/bin/env python3
"""Handwritten Swift callers of the patched, generated CUDApple host wrapper."""
from pathlib import Path
root=Path(__file__).resolve().parent
template=r'''import Foundation

do {
    let runner = try MetalKernelRunner()
    var cases: [[String: Any]] = []
    var total = 0
    for n in [1,2,3,4,17,255,256,257,1003] {
        let guardCount = n < 5 ? 0 : 64
        let count = n + guardCount
        let sentinel: Float = 123456.75
        let a: [Float] = (0..<count).map { i in
            if i % 7 == 0 { return 0 }
            if i % 11 == 0 { return -0.25 }
            return Float((i*37)%2003+1)/113.0
        }
        let b: [Float] = (0..<count).map { Float(($0*61)%1009-504)/64.0 }
        let initial = [Float](repeating: sentinel, count: count)
        let scale: Float = 1.003
        let bias: Float = -0.017
        __CALL__
        var mismatches = 0
        var maxError: Float = 0
        for i in 0..<count {
            let expected: Float = i < n ? (__REFERENCE__) : sentinel
            let error = abs(result[i] - expected)
            maxError = max(maxError, error)
            let tolerance: Float = i < n ? 2e-6 + 2e-6 * abs(expected) : 0
            if !result[i].isFinite || error > tolerance { mismatches += 1 }
        }
        total += mismatches
        cases.append(["n": n, "guard_elements": guardCount, "mismatches": mismatches, "max_abs_error": maxError])
    }
    var unsupportedRejected = false
    do {
        let _: [Float] = try runner.executeKernel(inputs: [(data: [Float](repeating: 1, count: 8), type: Float.self), (data: Double(1), type: Double.self)], outputType: Float.self)
    } catch MetalError.invalidInput { unsupportedRejected = true }
    let report: [String: Any] = ["kernel": "__KERNEL__", "cases": cases, "mismatches": total, "unsupported_scalar_rejected_before_dispatch": unsupportedRejected, "pass": total == 0 && unsupportedRejected]
    let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
    if total != 0 || !unsupportedRejected { exit(1) }
} catch {
    fputs("Swift probe failed: \(error)\n", stderr)
    exit(2)
}
'''
for name,call,reference in [
    ('vector','let result = try runner.vectorAdd(vec1: a, vec2: b, res: initial, dim: Int32(n))','a[i] + b[i]'),
    ('depth','let result = try runner.depthAffine(depth: a, output: initial, n: Int32(n), scale: scale, bias: bias)','a[i] > 0 ? max(scale * a[i] + bias, 0) : 0')]:
    d=root/'support'/name
    d.mkdir(parents=True, exist_ok=True)
    (d/'main.swift').write_text(template.replace('__CALL__',call).replace('__REFERENCE__',reference).replace('__KERNEL__',name))
