#!/usr/bin/env python3
"""Extract a literal emitted by CUDAM without importing its broken package.

The fixture kernels appended below are handwritten support code. Only the seven
helper definitions are byte-exact upstream generated code. No CUDA parsing is
claimed by this component probe.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "source/core/translator/kernel_translator.py"
tree = ast.parse(src.read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KernelTranslator")
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_generate_simd_utilities")
assert len(method.body) == 1 and isinstance(method.body[0], ast.Return)
literal = ast.literal_eval(method.body[0].value)
(ROOT / "generated/upstream_simd_helpers.metal").write_text(literal)
metadata = {"source": str(src.relative_to(ROOT)), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "method": method.name, "line_start": method.lineno, "line_end": method.end_lineno,
            "literal_sha256": hashlib.sha256(literal.encode()).hexdigest(),
            "extraction": "Python ast.literal_eval of exact returned string; package import bypassed; no translation claim"}
(ROOT / "generated/provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
header = "#include <metal_stdlib>\nusing namespace metal;\n"
# Both explicit-global and unqualified calls are exercised: the first prevents
# accidental resolution to Apple's similarly named intrinsics hiding the bug.
def fixture(prefix, name):
    return f"""
// Handwritten dispatch fixture, not translated CUDA.
kernel void {name}(device uint* out [[buffer(0)]],
                  constant uint& mode [[buffer(1)]],
                  uint tid [[thread_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]]) {{
    bool p = mode == 0 ? false : mode == 1 ? true : ((lane + tid / 32) % 3 == 0);
    uint value = 100 + tid * 3;
    out[tid * 7 + 0] = {prefix}simd_ballot(p);
    out[tid * 7 + 1] = {prefix}simd_all(p);
    out[tid * 7 + 2] = {prefix}simd_any(p);
    out[tid * 7 + 3] = {prefix}simd_shuffle(value, 7u);
    out[tid * 7 + 4] = {prefix}simd_shuffle_up(value, 1u);
    out[tid * 7 + 5] = {prefix}simd_shuffle_down(value, 1u);
    out[tid * 7 + 6] = {prefix}simd_shuffle_xor(value, 1u);
}}
"""
(ROOT / "generated/upstream_probe.metal").write_text(header + literal + fixture("::", "probe"))
(ROOT / "generated/upstream_unqualified_probe.metal").write_text(header + literal + fixture("", "probe"))
# Candidate correction only for full, converged 32-lane groups and legacy
# unmasked intrinsics. This is authored repair code, never called translation.
fixed = """// EXPERIMENTAL authored repair: full active 32-lane SIMD group only.
inline uint simd_ballot(bool p) { return uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(p))); }
inline bool simd_all(bool p) { return metal::simd_all(p); }
inline bool simd_any(bool p) { return metal::simd_any(p); }
inline uint simd_shuffle(uint v, uint lane) { return metal::simd_shuffle(v, lane); }
inline uint simd_shuffle_up(uint v, uint d) { return metal::simd_shuffle_up(v, d); }
inline uint simd_shuffle_down(uint v, uint d) { return metal::simd_shuffle_down(v, d); }
inline uint simd_shuffle_xor(uint v, uint mask) { return metal::simd_shuffle_xor(v, mask); }
"""
(ROOT / "generated/candidate_fixed_helpers.metal").write_text(fixed)
(ROOT / "generated/candidate_fixed_probe.metal").write_text(header + fixed + fixture("::", "probe"))
# A positive hardware/numerics control. This body was written by the experiment
# author, not obtained from any CUDAM translator.
(ROOT / "generated/handwritten_vector_control.metal").write_text(header + """
kernel void vector_depth(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < n) { out[i] = a[i] * 0.25f + b[i]; }
}
""")
print(json.dumps(metadata, indent=2))
