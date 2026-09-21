#!/usr/bin/env python3
"""Read-only executable call-chain audit; never executes the comparator."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;O=H/'link-calls-v2';O.mkdir(exist_ok=False)
R=json.loads((H/'prepared-v2/request.json').read_text());rows=[]
for name in ('parent-comparator','atomic-comparator'):
    p=H/'prepared-v2'/name
    h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==R['inputs'][str(p)]
    text=subprocess.check_output(['/opt/homebrew/opt/llvm/bin/llvm-objdump','-d','--demangle',str(p)],text=True)
    # Resolve static ARM64 branch destinations into the actual local Foundation.
    calls=[line.strip()for line in text.splitlines()if '\tbl\t'in line and 'normal_consistency::Foundation::'in line and '::$_'not in line]
    assert sum('Foundation::evaluate('in x for x in calls)==1
    assert sum('Foundation::Foundation('in x for x in calls)==1
    dynamic=subprocess.check_output(['/opt/homebrew/opt/llvm/bin/llvm-objdump','--macho','--bind','--lazy-bind',str(p)],text=True)
    assert 'normal_consistency'not in dynamic
    (O/(name+'-dynamic-bindings.txt')).write_text(dynamic)
    rows.append(dict(binary=str(p),sha256=h,static_calls=calls,foundation_dynamic_binding=False))
(O/'summary.json').write_text(json.dumps(dict(authority='Static branch/symbol resolution only; no runtime instrumentation',binaries=rows),indent=2)+'\n')
(O/'manifest.json').write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in O.iterdir()if p.is_file()}),indent=2)+'\n')
print(json.dumps(rows,indent=2))
