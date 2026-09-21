import Foundation

print("\n=== CUDApple Kernel Execution ===")
print("• Emulating CUDA kernel: depthAffine")

let problemSize = 1000000
let inputSize = problemSize  // For 1D kernels, inputSize = problemSize
var depthAffine_depth: [Float] = Array(repeating: Float(0), count: problemSize)
var depthAffine_output: [Float] = Array(repeating: Float(0), count: problemSize)
var depthAffine_n: [Int32] = Array(repeating: Int32(0), count: problemSize)
var depthAffine_scale: [Float] = Array(repeating: Float(0), count: problemSize)
var depthAffine_bias: [Float] = Array(repeating: Float(0), count: problemSize)

for i in 0..<problemSize {
}

print("\n=== Input Values ===\n")
for i in 0..<min(5, inputSize) {
    if i < min(5, depthAffine_depth.count) { print("depth[\(i)] = \(depthAffine_depth[i])") }
    if i < min(5, depthAffine_output.count) { print("output[\(i)] = \(depthAffine_output[i])") }
}


do {
    // Initialize our Metal kernel runner
    let runner = try MetalKernelRunner()
    
    let startTime = CFAbsoluteTimeGetCurrent()
    // Create inputs array to help Swift compiler with type checking
let kernelInputs: [(data: Any, type: Any.Type)] = [
    (data: depthAffine_depth, type: Float.self),
    (data: depthAffine_output, type: Float.self),
    (data: UInt32(depthAffine_n[0]), type: UInt32.self),
    (data: depthAffine_scale[0], type: Float.self),
    (data: depthAffine_bias[0], type: Float.self)
]
let result = try runner.executeKernel(inputs: kernelInputs, outputType: Float.self)
    let endTime = CFAbsoluteTimeGetCurrent()
    
    print("• Kernel execution completed in \(String(format: "%.3f", (endTime - startTime) * 1000))ms")
    
    print("\n=== Results ===")
    print("• First 5 output values:")
    for i in 0..<min(5, result.count) {
        print("  [\(i)]: \(result[i])")
    }
} catch {
    print("\n[ERROR] \(error)")
    exit(EXIT_FAILURE)
}
