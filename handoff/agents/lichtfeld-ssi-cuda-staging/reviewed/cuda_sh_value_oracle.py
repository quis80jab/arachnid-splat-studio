#!/usr/bin/env python3
"""Actual pinned q16 SH VALUE oracle, isolated cached NVRTC on scanstation2.

python3 -B tools/training_parity/cuda_sh_value_oracle.py --run
No --run: prepare in memory only. No downloads/installers/toolchain changes.
Each --run creates one new evidence directory and one separate remote TEMP
directory. Two deterministic workloads run in one bounded child. Never retry
an interrupted host/runtime automatically. Header generated only after success.
"""
import argparse
import base64
import datetime
import inspect
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
import cuda_runtime_oracle as previous
from cuda_regularization_oracle import preflight
from freeze import PIN, ROOT, git, sha
from prepare_oracle import function_excerpt
from probe_reference import SSH_OPTIONS, configured_aliases

HERE = Path(__file__).resolve().parent
HEADER = ROOT / "tests/mac_sh_value_cuda_fixture.hpp"
CODEC = "src/training/include/lfs/training/sh_value_codec.cuh"
QUANT = "src/training/kernels/sh_value_quant_kernels.cu"
LAYOUT = "src/core/cuda/kernels/sh_layout.cu"
LAYOUT_HEADER = "src/core/include/core/cuda/sh_layout.cuh"
SOURCES = (CODEC, QUANT, LAYOUT, LAYOUT_HEADER,
           "src/core/include/core/sh_value_quant.hpp",
           "src/training/include/lfs/training/sh_value_codec.hpp",
           "src/training/sh_value_storage.cpp", "src/training/CMakeLists.txt")
GUARDS = [0x4b123456, 0xcb765432, 0xdeadbeef, 0x13579bdf]
ARRAY_FIELDS = ("canonical_bits", "source_float4_bits", "codes_words", "bounds_bits",
                "decoded_float4_bits", "range_bits", "indices_words", "remapped_float4_bits",
                "remapped_codes_words", "remapped_bounds_bits")
META_FIELDS = ("n", "capacity", "k", "operation", "index_words", "dst_n", "dst_capacity",
               "initial_float_word", "initial_code_word", "initial_bound_word", "initial_decode_word",
               "range_k", "range_offset", "range_count", "expect_mac_encode_refusal", "expect_mac_decode_refusal")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def words_bytes(words):
    return struct.pack("<" + "I" * len(words), *words)


def bits(value):
    try:
        return struct.unpack("<I", struct.pack("<f", value))[0]
    except OverflowError:
        return 0xff800000 if value < 0 else 0x7f800000


def value(word):
    return struct.unpack("<f", struct.pack("<I", word))[0]


def f32(x):
    return value(bits(x))


def padded(n):
    return (n + 31) // 32 * 32


def slots(k):
    return (k * 3 + 3) // 4


def f4_at(p, c, k):
    return ((p // 32) * slots(k) * 32 + (c // 4) * 32 + p % 32) * 4 + c % 4


def q_at(p, c, k):
    return p // 32 * k * 96 + c * 32 + p % 32


def prepare_source():
    raw = {p: git("show", PIN + ":" + p) for p in SOURCES}
    excerpts = []

    def take(path, token, start=None):
        text, first, last = function_excerpt(raw[path].decode(), token, start)
        excerpts.append({"path": path, "symbol": token.rstrip("("), "start_line": first,
                         "end_line": last, "source_sha256": sha(raw[path]), "excerpt_sha256": sha(text.encode())})
        return text

    reorder_constant = next(line for line in raw[LAYOUT_HEADER].decode().splitlines()
                            if "inline constexpr std::uint32_t kShReorderSize =" in line)
    preamble = """// SPDX-License-Identifier: GPL-3.0-or-later
// Authored type/namespace assembly only. All codec/kernel bodies below verbatim.
#include <cuda/std/cstdint>
using cuda::std::uint16_t;
namespace std {
using cuda::std::uint16_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::int64_t;
}
static_assert(sizeof(uint16_t)==2 && sizeof(std::uint32_t)==4 && sizeof(std::int64_t)==8);
"""
    parts = [preamble, "namespace lfs::core {", reorder_constant,
             take(LAYOUT, "shAt_device(", "__device__"),
             take(LAYOUT, "read_pack4(", "__device__"),
             take(LAYOUT, "reorder_sh_kernel(", "__global__"),
             take(LAYOUT, "gather_self_kernel(", "template <typename IndexT, typename ElemT = float4>"),
             take(LAYOUT, "zero_at_indices_kernel(", "template <typename IndexT>"), "}",
             take(CODEC, "namespace lfs::training::sh_value"),
             "namespace lfs::training::sh_value {",
             take(QUANT, "shAtF4(", "__device__"),
             take(QUANT, "encode_float4_to_u16_block_kernel(", "__global__"),
             take(QUANT, "decode_u16_to_float4_kernel(", "__global__"),
             take(QUANT, "decode_u16_range_to_canonical_kernel(", "__global__"), "}"]
    text = "\n\n".join(parts) + "\n"
    symbols = {"reorder": "&lfs::core::reorder_sh_kernel",
               "gather_i32": "&lfs::core::gather_self_kernel<int>",
               "gather_i64": "&lfs::core::gather_self_kernel<std::int64_t>",
               "zero_i32": "&lfs::core::zero_at_indices_kernel<int>",
               "zero_i64": "&lfs::core::zero_at_indices_kernel<std::int64_t>",
               "encode": "&lfs::training::sh_value::encode_float4_to_u16_block_kernel",
               "decode": "&lfs::training::sh_value::decode_u16_to_float4_kernel",
               "range": "&lfs::training::sh_value::decode_u16_range_to_canonical_kernel"}
    return {"pinned_ref": PIN, "text": text, "sha256": sha(text.encode()), "symbols": symbols,
            "sources": [{"path": p, "sha256": sha(b), "git_blob": git("rev-parse", PIN + ":" + p).decode().strip()}
                        for p, b in raw.items()], "excerpts": excerpts,
            "preamble": preamble, "preamble_sha256": sha(preamble.encode()),
            "reorder_constant": reorder_constant, "reorder_constant_sha256": sha(reorder_constant.encode()),
            "upstream_fast_math_lines": [{"line": i, "text": line} for i, line in
                                          enumerate(raw[SOURCES[-1]].decode().splitlines(), 1) if "use_fast_math" in line],
            "adaptation": "Verbatim codec namespace, helpers and kernels. Anonymous namespaces are flattened for NVRTC name expressions; official cuda::std integer aliases replace host cstdint includes. Host wrappers, allocation, capacity, initialization, launch/skip decisions and sequence orchestration are authored scaffold, NOT actual CUDA application behavior."}


def fixture_inputs():
    def make(name, n, k, pattern="dyadic", zero_init=False):
        cap = n + 33
        v = [bits(((p * 29 + c * 17) % 257 - 128) / 32 + (p // 256) * 8)
             for p in range(n) for c in range(k * 3)]
        if pattern == "zero": v = [bits(0)] * len(v)
        if pattern == "constant": v = [bits(.3)] * len(v)
        if pattern == "sentinel_pos": v = [bits(2e30)] * len(v)
        if pattern == "sentinel_neg": v = [bits(-2e30)] * len(v)
        if pattern == "epsilon": v = [bits(5e-21)] * len(v); v[0] = bits(0)
        if pattern == "ties":
            sequence = [bits(0), bits(1), bits(.5), bits(.5)-1, bits(.5)+1,
                        bits(17.5/65535), bits(17.5/65535)-1, bits(17.5/65535)+1, bits(32768.5/65535)]
            v = [sequence[i % len(sequence)] for i in range(len(v))]
        if pattern == "numerator_overflow": v = [bits(2e35)] * len(v)
        if pattern == "range_overflow": v = [0x7f7fffff] * len(v); v[0] = 0xff7fffff
        if pattern == "nan_active": v[-1] = 0x7fc12345
        if pattern == "inf_active": v[-1] = 0x7f800000
        return {"name": name, "n": n, "capacity": cap, "k": k, "pattern": pattern,
                "operation": 0, "index_words": 0, "dst_n": 0, "dst_capacity": 0, "indices_words": [],
                "canonical_bits": v, "initial_float_word": bits(123),
                "initial_code_word": 0 if zero_init else 0xa55a5aa5,
                "initial_bound_word": 0 if zero_init else bits(123),
                "initial_decode_word": 0 if zero_init else bits(123),
                "range_k": min(k, 3), "range_offset": 1 if n*k else 0,
                "range_count": max(0, n*min(k, 3)*3-1),
                "expect_mac_encode_refusal": int(pattern in ("nan_active", "inf_active")),
                "expect_mac_decode_refusal": int(pattern in ("range_overflow", "inf_active"))}

    cases = [make(f"boundary_n{n}_k{k}", n, k) for n in (0,1,31,32,33,255,256,257) for k in (0,3,8,15)]
    for pattern in ("zero", "constant", "sentinel_pos", "sentinel_neg", "epsilon", "ties",
                    "numerator_overflow", "range_overflow", "padding_poison", "nan_active", "inf_active"):
        cases.append(make(pattern + "_n33_k15", 33, 15, pattern))
    cases.append(make("initialized_zero_n33_k15",33,15,zero_init=True))
    for op, width in ((1,1),(1,2),(2,1),(2,2)):
        c = make(("gather" if op==1 else "zero") + f"_i{width*32}_n257_k15",257,15)
        rows = ([256 if i%2 else 256-i for i in range(257)] if op==1 else [0,1,31,32,255,256])
        c.update(operation=op,index_words=width,dst_n=257,dst_capacity=290)
        c["indices_words"] = [word for p in rows for word in ([p] if width==1 else [p,0])]
        cases.append(c)
    for c in cases:
        c["input_sha256"] = sha(canonical_json(c))
    return cases


def rounding_probe_inputs():
    """Additional predeclared near-half-bin cases; never replace the baseline.

    Generate the input values independently of any GPU's output. Each block
    includes exact endpoints and the adjacent binary32 values around random
    mathematical quantization thresholds, over a range of exponent/offsets.
    """
    rng = random.Random(0x53485632)
    template = fixture_inputs()[15]  # n=32, k=15, complete wrapper contract
    cases = []
    for index in range(32):
        exponent = index - 16
        span = f32(math.ldexp(rng.uniform(1.0, 2.0), exponent))
        lo = f32(span * rng.uniform(-2.0, 2.0))
        hi = f32(lo + span)
        values = [bits(lo), bits(hi)]
        while len(values) < 32 * 45:
            code = rng.randrange(1, 65534)
            center = f32(lo + (hi - lo) * ((code + .5) / 65535))
            word = bits(center)
            # Integer +/- one walks both float neighbors regardless of sign.
            values.extend([word - 1, word, word + 1])
        case = {**template, "name": f"rounding_exp{exponent:+d}_{index:02d}",
                "pattern": "seeded_near_half_bins_v1", "canonical_bits": values[:32*45]}
        case.pop("input_sha256", None)
        case["input_sha256"] = sha(canonical_json(case))
        cases.append(case)
    return cases


def remote_cases(request, C, cu, upload, download, launch, free_all):
    """Injected scaffold: CUDA output only; no CPU codec/expected-value math."""
    import hashlib
    import json
    import struct
    import time

    guard = request["guards"]
    runs, timings = [], []
    def digest(words):
        return hashlib.sha256(struct.pack("<"+"I"*len(words),*words)).hexdigest()
    for repeat in range(2):
        observed = []
        for inp in request["inputs"]:
            begin = time.perf_counter()
            c = dict(inp); n,k,cap = c["n"],c["k"],c["capacity"]
            cells,slot = 3*k,(3*k+3)//4
            pad = lambda x: (x+31)//32*32
            nf,nq,nb = pad(cap)*slot*4,pad(cap)*cells//2,((cap+255)//256*2 if k else 0)
            live = bool(n and k)
            buffers = {}
            def alloc(name, words):
                buffers[name] = (upload(words+guard,C.c_uint32),len(words),words)
                return buffers[name][0]
            def read(name):
                ptr,count,initial = buffers[name]
                return download(ptr,count,C.c_uint32) if count else []
            canonical = alloc("canonical",c["canonical_bits"])
            source = alloc("source",[c["initial_float_word"]]*nf)
            q = alloc("codes",[c["initial_code_word"]]*nq)
            b = alloc("bounds",[c["initial_bound_word"]]*nb)
            decoded = alloc("decoded",[c["initial_decode_word"]]*nf)
            snapshots = alloc("range",[c["initial_decode_word"]]*c["range_count"])
            c["launches"] = []
            def execute(key, blocks, args):
                launch(key,blocks,args)
                c["launches"].append({"kernel":key,"blocks":blocks,"threads":256})
            if live:
                execute("reorder",(pad(n)+255)//256,
                        [canonical,source,C.c_uint32(n),C.c_uint32(k),C.c_uint32(pad(n)),C.c_uint32(slot)])
            c["reordered_float4_bits"] = read("source")
            if c["pattern"] == "padding_poison":
                # Host-authored INPUT poisoning only, explicitly not a CUDA op.
                poison = c["reordered_float4_bits"][:]
                for p in range(pad(cap)):
                    for cell in range(slot*4):
                        if p>=n or cell>=cells:
                            at=((p//32)*(slot*32)+(cell//4)*32+p%32)*4+cell%4
                            poison[at]=0x7fc12345
                source = alloc("poison_source",poison)
            c["source_float4_bits"] = read("poison_source" if c["pattern"]=="padding_poison" else "source")
            if live:
                execute("encode",(n+255)//256,[source,q,b,C.c_uint32(n),C.c_uint32(slot),C.c_uint32(cells)])
                execute("decode",(n+255)//256,[q,b,decoded,C.c_uint32(n),C.c_uint32(slot),C.c_uint32(cells)])
            if c["range_count"]:
                execute("range",(c["range_count"]+255)//256,
                        [q,b,snapshots,C.c_uint64(c["range_offset"]),C.c_uint64(c["range_count"]),
                         C.c_uint32(c["range_k"]*3),C.c_uint32(cells)])
            c.update(codes_words=read("codes"),bounds_bits=read("bounds"),
                     decoded_float4_bits=read("decoded"),range_bits=read("range"),
                     remapped_float4_bits=[],remapped_codes_words=[],remapped_bounds_bits=[])
            if c["operation"]:
                dn,dc=c["dst_n"],c["dst_capacity"]
                indices=alloc("indices",c["indices_words"])
                # All remap output capacity is host-initialized to zero; actual
                # kernels supply live gather/zero and re-encode values.
                remap=alloc("remap",[0]*(pad(dc)*slot*4))
                rq=alloc("remap_codes",[0]*(pad(dc)*cells//2))
                rb=alloc("remap_bounds",[0]*((dc+255)//256*2))
                count=len(c["indices_words"])//c["index_words"]
                suffix="i32" if c["index_words"]==1 else "i64"
                if c["operation"]==1:
                    execute("gather_"+suffix,(dn+255)//256,
                            [decoded,remap,indices,C.c_uint32(dn),C.c_uint32(0),C.c_uint32(slot)])
                else:
                    # Device-to-device copy is scaffold initialization, not a
                    # replacement for the actual pinned CUDA zero kernel.
                    cu("cuMemcpyDtoD_v2",[C.c_uint64,C.c_uint64,C.c_size_t],remap,decoded,nf*4)
                    execute("zero_"+suffix,(count+255)//256,[remap,indices,C.c_uint32(count),C.c_uint32(slot)])
                c["remapped_float4_bits"]=read("remap")
                execute("encode",(dn+255)//256,[remap,rq,rb,C.c_uint32(dn),C.c_uint32(slot),C.c_uint32(cells)])
                c["remapped_codes_words"]=read("remap_codes")
                c["remapped_bounds_bits"]=read("remap_bounds")
            c["guards"] = {name:download(ptr,C.c_uint32(count).value+len(guard),C.c_uint32)[count:]
                           for name,(ptr,count,initial) in buffers.items()}
            c["readonly_unchanged"] = {name:read(name)==initial for name,(ptr,count,initial) in buffers.items()
                                        if name in ("canonical","indices","poison_source")}
            c["source_unchanged_after_encode"] = read("poison_source" if c["pattern"]=="padding_poison" else "source")==c["source_float4_bits"]
            c["output_sha256"] = {field:digest(c[field]) for field in request["array_fields"]}
            c["kernel_executed"] = live
            c["empty_semantics_authority"] = "actual kernels" if live else "host launch-wrapper skip emulation only; no CUDA kernel executed"
            observed.append(c)
            free_all()
            timings.append({"repeat":repeat+1,"case":c["name"],"synchronized_wall_seconds":time.perf_counter()-begin})
        runs.append(observed)
    blobs=[json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode() for r in runs]
    return {"runs":runs,"repeat_sha256":[hashlib.sha256(b).hexdigest() for b in blobs],
            "repeat_equal":blobs[0]==blobs[1],"timings":timings,
            "timing_scope":"Synchronized host wall time with allocations/transfers; not kernel benchmark"}


def build_worker():
    original = inspect.getsource(previous.remote_worker)
    start = original.index('            if not cached:\n')
    end = original.index('            with zipfile.ZipFile(archive)',start)
    worker = original[:start] + '            if not cached:\n                raise RuntimeError("Verified cache required; downloads forbidden")\n' + original[end:]
    start = worker.index('            offset = ptx.index(".entry "')
    end = worker.index('        finally:\n            nv("nvrtcDestroyProgram"',start)
    worker = worker[:start]+worker[end:]
    start = worker.index('            def l1_case(u8):')
    end = worker.index('        finally:\n            if module:',start)
    worker = worker[:start]+'''            result["stage"] = "kernel_execution"
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all))
            result["status"] = "actual_cuda_executed_pending_local_audit"
            result["stage"] = "complete"
'''+worker[end:]
    start = worker.index('    result["not_validated"] = ')
    end = worker.index('    (scratch / "result.json")',start)
    worker = worker[:start]+'    result["not_validated"] = request["not_validated"]\n'+worker[end:]
    worker = ("import json,sys\nfrom pathlib import Path\n"+inspect.getsource(remote_cases)+"\n"+worker+
              '\nrequest=json.loads(Path(sys.argv[1]).read_text())\nprint(json.dumps(remote_worker(request,Path(sys.argv[1]).parent),allow_nan=False))\n')
    compile(worker,"sh-value-worker.py","exec")
    return worker,{"path":str(Path(previous.__file__).relative_to(ROOT)),
                   "file_sha256":sha(Path(previous.__file__).read_bytes()),
                   "original_remote_worker_sha256":sha(original.encode()),"derived_worker_sha256":sha(worker.encode()),
                   "changes":["Cache-only dependency refusal replaces download branch", "Remove unrelated L1 PTX assertion",
                              "Replace workload and exclusions; NVRTC/driver/memory/launch helpers unchanged"]}


BOOTSTRAP = '''import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch=pathlib.Path(tempfile.gettempdir())/SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache=pathlib.Path(tempfile.gettempdir())/'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
for p in REQUEST['packages']:
 archive=cache/p['filename']
 if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
  print(json.dumps({'status':'blocked_verified_cached_wheel_missing','scratch':str(scratch)}));sys.exit(0)
 shutil.copyfile(archive,scratch/p['filename'])
(scratch/'worker.py').write_text(WORKER)
(scratch/'request.json').write_text(json.dumps(REQUEST))
try:
 proc=subprocess.run([sys.executable,'-B',str(scratch/'worker.py'),str(scratch/'request.json')],capture_output=True,text=True,timeout=90)
 if proc.returncode:
  result={'status':'remote_worker_failed','exit_code':proc.returncode,'scratch':str(scratch),'stderr_tail':proc.stderr[-6000:],'stdout_tail':proc.stdout[-2000:]}
 else: result=json.loads(proc.stdout)
except subprocess.TimeoutExpired:
 result={'status':'remote_worker_timeout','scratch':str(scratch),'timeout_seconds':90}
(scratch/'supervisor-result.json').write_text(json.dumps(result,allow_nan=False))
print(json.dumps(result,allow_nan=False))
'''


def audit_case(c):
    """Independent offline structural and binary32 sanity; CUDA bytes remain authority."""
    n,k,cap=c["n"],c["k"],c["capacity"]
    live=bool(n and k); cells=k*3; slot=slots(k)
    nf,nq,nb=padded(cap)*slot*4,padded(cap)*cells//2,((cap+255)//256*2 if k else 0)
    errors=[]
    def check(ok,label):
        if not ok: errors.append(label)
    check(len(c["source_float4_bits"])==nf,"source extent")
    check(len(c["codes_words"])==nq and len(c["bounds_bits"])==nb,"q/bounds extent")
    check(len(c["decoded_float4_bits"])==nf,"decode extent")
    check(all(g==GUARDS for g in c["guards"].values()),"guard overwrite")
    check(all(c["readonly_unchanged"].values()) and c["source_unchanged_after_encode"],"input mutated")
    check(c["kernel_executed"]==live,"launch semantics")
    for field in ARRAY_FIELDS: check(sha(words_bytes(c[field]))==c["output_sha256"][field],field+" hash")
    reorder=[c["initial_float_word"]]*nf
    if live:
        for p in range(padded(n)):
            for cell in range(slot*4):
                reorder[f4_at(p,cell,k)] = c["canonical_bits"][p*cells+cell] if p<n and cell<cells else 0
    check(reorder==c["reordered_float4_bits"],"actual reorder permutation/tails/capacity")
    # Raw CUDA writes live rows only. Examine every untouched subword, including
    # the other half of a word shared with an odd final live row.
    codes=struct.unpack("<"+"H"*(nq*2),words_bytes(c["codes_words"]))
    for p in range(n,padded(cap)):
        for cell in range(cells):
            i=q_at(p,cell,k)
            check(codes[i]==((c["initial_code_word"]>>((i%2)*16))&65535),"q padding")
    for p in range(padded(cap)):
        for cell in range(slot*4):
            i=f4_at(p,cell,k)
            if not live or p>=n: check(c["decoded_float4_bits"][i]==c["initial_decode_word"],"decode padding")
            elif cell>=cells: check(c["decoded_float4_bits"][i]==0,"live float4 tail")
    for i in range(((n+255)//256)*2 if live else 0,nb):
        check(c["bounds_bits"][i]==c["initial_bound_word"],"bounds padding")
    code_deltas=[]
    for first in range(0,n if live else 0,256):
        vals=[value(c["source_float4_bits"][f4_at(p,cell,k)])
              for p in range(first,min(first+256,n)) for cell in range(cells)]
        lo,hi=value(bits(1e30)),value(bits(-1e30))
        for v in vals:
            if not math.isnan(v): lo=min(lo,v);hi=max(hi,v)
        block=first//256
        check(c["bounds_bits"][2*block:2*block+2]==[bits(lo),bits(hi)],"independent block bounds")
        for p in range(first,min(first+256,n)):
            for cell in range(cells):
                v=value(c["source_float4_bits"][f4_at(p,cell,k)])
                numerator=f32(65535*f32(v-lo)); span=max(f32(hi-lo),f32(1e-20))
                scaled=numerator/span
                if math.isnan(scaled): expected=0
                elif scaled<=0: expected=0
                elif scaled>=65535: expected=65535
                else: expected=math.floor(f32(scaled)+.5)
                code_deltas.append(abs(codes[q_at(p,cell,k)]-expected))
    # --use_fast_math is pinned build behavior: capture small code differences
    # from precise host division, do not replace actual bytes with host values.
    maximum=max(code_deltas,default=0)
    check(maximum<=1,"code differs by more than one from independent precise-div model")
    expected_range=[]
    for i in range(c["range_offset"],c["range_offset"]+c["range_count"]):
        p,cell=divmod(i,c["range_k"]*3)
        expected_range.append(c["decoded_float4_bits"][f4_at(p,cell,k)])
    check(c["range_bits"]==expected_range,"range versus actual decoded rows")
    if c["operation"]:
        rows=c["indices_words"][::c["index_words"]]
        if c["operation"]==1:
            expected=[0]*(padded(c["dst_capacity"])*slot*4)
            for p,src in enumerate(rows):
                for cell in range(slot*4): expected[f4_at(p,cell,k)]=c["decoded_float4_bits"][f4_at(src,cell,k)]
        else:
            expected=c["decoded_float4_bits"][:]
            for p in rows:
                for cell in range(slot*4): expected[f4_at(p,cell,k)]=0
        check(expected==c["remapped_float4_bits"],"actual live remap")
    return {"passed":not errors,"errors":sorted(set(errors)),"precise_div_code_mismatches":sum(d!=0 for d in code_deltas),
            "max_precise_div_code_delta":maximum,"scope":"Independent permutation/bounds/rounding sanity, exact canaries and range/remaps; not a CPU substitution for CUDA results"}


def binary_fixture(cases):
    data=bytearray(b"LFSQV001"+struct.pack("<I",len(cases)))
    for c in cases:
        name=c["name"].encode("ascii")
        data+=struct.pack("<I",len(name))+name
        data+=words_bytes([c[field] for field in META_FIELDS])
        for field in ARRAY_FIELDS:
            data+=struct.pack("<I",len(c[field]))+words_bytes(c[field])
    return bytes(data)


def generate_header(fixture, fixture_path, binary_path):
    # Compact metadata and strict stdlib-only binary loader; never quantizes or
    # constructs expected values. Every returned array came from saved inputs
    # or actual CUDA output. Offline tests authenticate the complete blob.
    constants={"pinned_ref":PIN,"source_sha256":fixture["source_provenance"]["sha256"],
               "fixture_path":str(fixture_path.relative_to(ROOT)),"fixture_sha256":sha(fixture_path.read_bytes()),
               "binary_path":str(binary_path.relative_to(ROOT)),"binary_sha256":sha(binary_path.read_bytes())}
    lines=["// Actual CUDA NVRTC output fixture. SPDX-License-Identifier: GPL-3.0-or-later", "#pragma once",
           "#include <cstdint>","#include <filesystem>","#include <fstream>","#include <stdexcept>",
           "#include <string>","#include <utility>","#include <vector>","namespace mac_sh_value_cuda_fixture {"]
    lines += ['inline constexpr const char* '+key+' = '+json.dumps(v)+';' for key,v in constants.items()]
    lines += ["// All vectors hold raw little-endian uint32 words; bit_cast floats, never numeric-cast.",
              "// Codes pack adjacent uint16 lanes low/high. Operation: 0 roundtrip, 1 gather, 2 zero.",
              "// n/capacity/k describe source; dst_n/dst_capacity describe optional remap.",
              "// Empty N/K: wrapper skip only, NOT actual CUDA kernel execution.",
              "// Remap: decode base codes -> gather/zero live rows -> encode fresh destination bounds.",
              "// zero operation preserves decoded non-live canaries via scaffold D2D initialization.",
              "// Nonfinite encode and overflow decode cases intentionally require Mac refusal.",
              "struct Case {", "    std::string name;"]
    lines += ["    std::uint32_t "+", ".join(META_FIELDS)+";"]
    lines += ["    std::vector<std::uint32_t> "+", ".join(ARRAY_FIELDS)+";", "};"]
    lines += ['inline std::vector<Case> load(const std::filesystem::path& file) {',
              '    std::ifstream stream(file, std::ios::binary);',
              '    if (!stream) throw std::runtime_error("Cannot open SH CUDA fixture");',
              '    if (std::filesystem::file_size(file) > 8*1024*1024) throw std::runtime_error("Oversized SH CUDA fixture");',
              '    auto bytes = [&](char* p, std::size_t n) { if (!stream.read(p,n)) throw std::runtime_error("Truncated SH CUDA fixture"); };',
              '    auto u32 = [&]() { unsigned char b[4]; bytes(reinterpret_cast<char*>(b),4); return std::uint32_t(b[0]) | (std::uint32_t(b[1])<<8) | (std::uint32_t(b[2])<<16) | (std::uint32_t(b[3])<<24); };',
              '    char magic[8]; bytes(magic,8); if (std::string(magic,8)!="LFSQV001") throw std::runtime_error("Invalid SH CUDA fixture magic");',
              '    auto count=u32(); if (count>128) throw std::runtime_error("SH CUDA fixture count");',
              '    std::vector<Case> result; result.reserve(count);',
              '    for (std::uint32_t i=0;i<count;++i) { Case c{};',
              '        auto n=u32(); if (n>128) throw std::runtime_error("SH fixture name length"); c.name.resize(n); bytes(c.name.data(),n);']
    lines += ['        c.'+field+'=u32();' for field in META_FIELDS]
    lines += ['        for (auto* v : {'+', '.join('&c.'+field for field in ARRAY_FIELDS)+'}) {',
              '            auto n=u32(); if (n>250000) throw std::runtime_error("SH fixture array length");',
              '            v->resize(n); for (auto& word:*v) word=u32();', '        }',
              '        result.push_back(std::move(c));', '    }',
              '    if (stream.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Trailing SH fixture bytes");',
              '    return result;', '}', '} // namespace mac_sh_value_cuda_fixture', '']
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run",action="store_true")
    parser.add_argument("--rounding-probe", action="store_true",
                        help="Capture separate seeded rounding-boundary evidence; preserve the baseline header")
    args=parser.parse_args();source=prepare_source();worker,reused=build_worker()
    inputs=rounding_probe_inputs() if args.rounding_probe else fixture_inputs()
    header=ROOT/"tests/mac_sh_value_rounding_cuda_fixture.hpp" if args.rounding_probe else HEADER
    if not args.run:
        print(json.dumps({"status":"prepared_not_executed","source_sha256":source["sha256"],"cases":len(inputs),"worker_sha256":sha(worker.encode())}));return 0
    if "scanstation2" not in configured_aliases(): parser.error("Existing scanstation2 alias required")
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output=HERE/("evidence/cuda-sh-value-"+stamp);output.mkdir(exist_ok=False)
    protected=[Path(previous.__file__),previous.FIXTURE,previous.EVIDENCE,HERE/"cuda_regularization_oracle.py",
               HERE/"oracle/oracle.cu",HERE/"oracle/provenance.json"]
    before={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in protected}
    result={"status":"not_run","full_cuda_app_parity":False,"apple_comparison":"not_run_by_this_oracle"}
    packages=json.loads(previous.FIXTURE.read_text())["packages"]
    assert [(p["name"],p["version"],p["sha256"]) for p in packages]==list(previous.PACKAGES)
    request={"source":source,"packages":packages,"inputs":inputs,"guards":GUARDS,"array_fields":list(ARRAY_FIELDS),
             "not_validated":["Full CUDA application","Apple GPU comparison","Tensor wrappers/streams/capacity allocation",
                              "Production optimizer/checkpoints/trainer parity","IEEE half conversion","Invalid device indices"]}
    payload="WORKER="+ascii(worker)+"\nREQUEST="+ascii(request)+"\nSCRATCH_NAME="+ascii("lfs-cuda-sh-value-"+stamp)+"\n"+BOOTSTRAP
    (output/"request.json").write_text(json.dumps(request,indent=2,allow_nan=False)+"\n")
    (output/"controller-at-capture.py").write_bytes(Path(__file__).read_bytes())
    (output/"extracted.cu").write_text(source["text"])
    (output/"authored-worker.py").write_text(worker);(output/"authored-bootstrap.py").write_text(BOOTSTRAP)
    try:
        result["preflight"]=preflight()
        if not result["preflight"]["idle_enough"]: result["status"]="blocked_remote_busy_or_unavailable"
        else:
            process=subprocess.run(["ssh",*SSH_OPTIONS,"scanstation2",'python -c "import sys;exec(sys.stdin.read())"'],
                                   input=payload,text=True,capture_output=True,timeout=105)
            if process.returncode: result.update(status="ssh_failed",exit_code=process.returncode)
            else: result.update(json.loads(process.stdout))
        for ext,record in result.get("build",{}).get("artifacts",{}).items():
            data=base64.b64decode(record.pop("base64"));assert sha(data)==record["sha256"]
            (output/("compiled."+ext)).write_bytes(data)
        if result.get("runs"):
            runs=result.pop("runs")
            for i,run in enumerate(runs,1): (output/f"run-{i}.json").write_bytes(canonical_json(run)+b"\n")
            result["cases"]=runs[0]
            result["audits"]=[audit_case(c) for c in runs[0]]
            ok=result["repeat_equal"] and all(a["passed"] for a in result["audits"])
            result["status"]="bounded_cuda_sh_value_oracle_verified" if ok else "actual_cuda_executed_audit_failed"
    except (OSError,RuntimeError,ValueError,AssertionError,subprocess.TimeoutExpired) as exc:
        result.update(status="blocked_or_failed",error={"type":type(exc).__name__,"message":str(exc)[:2000]})
    after={str(p.relative_to(ROOT)):sha(p.read_bytes()) for p in protected}
    result.update(source_provenance=source,scaffold_provenance=reused,controller_sha256=sha(Path(__file__).read_bytes()),
                  request_sha256=sha((output/"request.json").read_bytes()),transport_payload_sha256=sha(payload.encode()),
                  prior_oracle_preservation={"before":before,"after":after,"unchanged":before==after})
    if "options" in result.get("build",{}):
        result["build"]["options_sha256"]=sha(canonical_json(result["build"]["options"]))
    if before!=after: result["status"]="prior_oracle_changed_during_run"
    fixture=output/"fixtures.json";fixture.write_bytes(canonical_json(result)+b"\n")
    summary={"status":result["status"],"fixture_path":str(fixture.relative_to(ROOT)),"fixture_sha256":sha(fixture.read_bytes()),
             "repeat_equal":result.get("repeat_equal"),"repeat_sha256":result.get("repeat_sha256"),
             "full_cuda_app_parity":False,"cases":len(result.get("cases",[])),"source_sha256":source["sha256"]}
    if result["status"]=="bounded_cuda_sh_value_oracle_verified":
        binary=output/"fixtures.bin";binary.write_bytes(binary_fixture(result["cases"]))
        header.write_text(generate_header(result,fixture,binary))
        summary.update(binary_path=str(binary.relative_to(ROOT)),binary_sha256=sha(binary.read_bytes()),
                       header_path=str(header.relative_to(ROOT)),header_sha256=sha(header.read_bytes()))
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2));return 0 if result["status"]=="bounded_cuda_sh_value_oracle_verified" else 2


if __name__=="__main__": sys.exit(main())
