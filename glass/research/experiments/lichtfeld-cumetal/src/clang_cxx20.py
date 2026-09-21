#!/usr/bin/env python3
"""Isolated invocation adapter: honor LichtFeld's C++20 on CuMetal host passes.

No compiler source/binary or LichtFeld source is modified. Retain exact argv.
"""
import json,os,pathlib,sys
root=pathlib.Path(__file__).resolve().parents[1]
before=sys.argv[1:]
after=['-std=c++20' if x=='-std=c++17' else x for x in before]
log_path=pathlib.Path(os.environ.get('LICHTFELD_CXX20_LOG',str(root/'logs/clang-cxx20-invocations.jsonl')))
with log_path.open('a') as f:
    f.write(json.dumps({'original_argv':before,'effective_argv':after})+'\n')
os.execv('/opt/homebrew/opt/llvm/bin/clang++',['/opt/homebrew/opt/llvm/bin/clang++',*after])
