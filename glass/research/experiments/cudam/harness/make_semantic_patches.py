"""Save two alternatives: conservative refusal and restricted GPU helper repair.
Neither repairs the absent upstream AST or claims end-to-end translation.
"""
import ast
import difflib
import json
from pathlib import Path
import types

ROOT = Path(__file__).resolve().parents[1]
relative = "core/translator/kernel_translator.py"
source = (ROOT / "source" / relative).read_text()
tree = ast.parse(source)
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KernelTranslator")
methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}

def replace_method(text, name, replacement):
    method = methods[name]
    lines = text.splitlines(keepends=True)
    lines[method.lineno-1:method.end_lineno] = [replacement]
    return "".join(lines)

fixed = (ROOT / "generated/candidate_fixed_helpers.metal").read_text()
candidate = replace_method(source, "_generate_simd_utilities",
    "    def _generate_simd_utilities(self) -> str:\n        return " + repr(fixed) + "\n")
for fn in ("simd_ballot", "simd_all", "simd_any", "simd_shuffle", "simd_shuffle_up", "simd_shuffle_down", "simd_shuffle_xor"):
    candidate = candidate.replace(': "' + fn + '"', ': "::' + fn + '"')
(ROOT / "generated/candidate_kernel_translator.py").write_text(candidate)
(ROOT / "patches/restricted-helpers-candidate.patch").write_text("".join(difflib.unified_diff(
    source.splitlines(True), candidate.splitlines(True), fromfile="a/"+relative, tofile="b/"+relative)))

closed = replace_method(source, "_generate_simd_utilities",
    '    def _generate_simd_utilities(self) -> str:\n'
    '        raise CudaTranslationError("Warp helpers are unsupported until CUDA lane semantics are validated")\n')
marker = "    def _map_cuda_function_to_metal(self, func_name: str) -> str:\n"
guard = '''        if func_name in {
            "__ballot", "__all", "__any", "__shfl", "__shfl_up", "__shfl_down", "__shfl_xor",
            "__ballot_sync", "__all_sync", "__any_sync", "__shfl_sync", "__shfl_up_sync",
            "__shfl_down_sync", "__shfl_xor_sync", "__activemask", "__syncwarp"
        }:
            raise CudaTranslationError("Unsupported CUDA warp operation: " + func_name)
'''
closed = closed.replace(marker, marker + guard)
(ROOT / "generated/fail_closed_kernel_translator.py").write_text(closed)
(ROOT / "patches/reject-unsafe-warp.patch").write_text("".join(difflib.unified_diff(
    source.splitlines(True), closed.splitlines(True), fromfile="a/"+relative, tofile="b/"+relative)))

# Execute only the reviewed method definitions. A lightweight method receiver
# avoids inventing absent CUDAM AST types. This tests refusal, not translation.
error_src = ROOT / "source/utils/error_handler.py"
namespace = {}
exec(compile(error_src.read_text(), str(error_src), "exec"), namespace)
error_type = namespace["CudaTranslationError"]
def load_method(text, name):
    c = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "KernelTranslator")
    m = next(n for n in c.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"CudaTranslationError": error_type}
    exec(compile(ast.Module(body=[m], type_ignores=[]), "isolated_method", "exec"), ns)
    return ns[name]
upstream = load_method(source, "_map_cuda_function_to_metal")
repaired = load_method(closed, "_map_cuda_function_to_metal")
receiver = types.SimpleNamespace(used_features=set())
names = ["__ballot", "__all", "__any", "__shfl", "__shfl_up", "__shfl_down", "__shfl_xor",
         "__ballot_sync", "__all_sync", "__any_sync", "__shfl_sync", "__shfl_up_sync", "__shfl_down_sync", "__shfl_xor_sync", "__activemask", "__syncwarp"]
results = []
for name in names:
    original = upstream(receiver, name)
    try:
        repaired(receiver, name)
        rejected = False
    except error_type:
        rejected = True
    results.append({"cuda_function": name, "upstream_emits": original, "fail_closed_rejects": rejected})
assert all(r["fail_closed_rejects"] for r in results)
assert load_method(candidate, "_generate_simd_utilities")(receiver) == fixed
assert load_method(candidate, "_map_cuda_function_to_metal")(receiver, "__ballot") == "::simd_ballot"
print(json.dumps({"scope": "isolated methods only, no package import or CUDA translation", "cases": results}, indent=2))
