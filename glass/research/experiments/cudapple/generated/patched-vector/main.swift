import Foundation

print("\n=== CUDApple Kernel Execution ===")
print("• Emulating CUDA kernel: vectorAdd")

let problemSize = 1000000
let inputSize = problemSize  // For 1D kernels, inputSize = problemSize
var vectorAdd_vec1: [Float] = Array(repeating: Float(0), count: problemSize)
var vectorAdd_vec2: [Float] = Array(repeating: Float(0), count: problemSize)
var vectorAdd_res: [Float] = Array(repeating: Float(0), count: problemSize)
var vectorAdd_dim: [Int32] = Array(repeating: Int32(0), count: problemSize)

for i in 0..<problemSize {
}

print("\n=== Input Values ===\n")
for i in 0..<min(5, inputSize) {
    if i < min(5, vectorAdd_vec1.count) { print("vec1[\(i)] = \(vectorAdd_vec1[i])") }
    if i < min(5, vectorAdd_vec2.count) { print("vec2[\(i)] = \(vectorAdd_vec2[i])") }
    if i < min(5, vectorAdd_res.count) { print("res[\(i)] = \(vectorAdd_res[i])") }
}


do {
    // Initialize our Metal kernel runner
    let runner = try MetalKernelRunner()
    
    let startTime = CFAbsoluteTimeGetCurrent()
    // Create inputs array to help Swift compiler with type checking
let kernelInputs: [(data: Any, type: Any.Type)] = [
    (data: vectorAdd_vec1, type: Float.self),
    (data: vectorAdd_vec2, type: Float.self),
    (data: vectorAdd_res, type: Float.self),
    (data: UInt32(vectorAdd_dim[0]), type: UInt32.self)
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
