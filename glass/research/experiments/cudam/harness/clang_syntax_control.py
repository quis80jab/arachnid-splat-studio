"""Prove bundled libclang and original fixture syntax work; not CUDAM parsing."""
from pathlib import Path
import json
import clang.cindex as ci

root = Path(__file__).resolve().parents[1]
args = ["-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib", "-std=c++14",
        "-include", str(root / "inputs/cuda_parse_support.h")]
tu = ci.Index.create().parse(str(root / "inputs/vector_depth.cu"), args=args)
diags = [{"severity": d.severity, "text": str(d)} for d in tu.diagnostics]
functions = [{"name": c.spelling, "kind": str(c.kind), "parameters": [a.spelling for a in c.get_arguments()]}
             for c in tu.cursor.walk_preorder() if c.kind == ci.CursorKind.FUNCTION_DECL]
ok = not any(d.severity >= ci.Diagnostic.Error for d in tu.diagnostics) and any(f["name"] == "vector_depth" for f in functions)
print(json.dumps({"status": "syntax_control_pass" if ok else "syntax_control_fail",
                  "library_path": ci.Config.library_path, "args": args, "diagnostics": diags,
                  "functions": functions, "cudam_parser_used": False}, indent=2))
raise SystemExit(0 if ok else 1)
