#!/usr/bin/env python3
"""CPU arithmetic model vs EXISTING immutable parent Apple raw output only."""
import json,math,sys
from pathlib import Path
sys.dont_write_bytecode=True
from audit_rounding_v2 import ROOT,CAPTURE,MODELS,POLICY,applications,eligibility,acceptable,dump,sha
from arithmetic_model import value
p=Path('/Users/ben/work/lichtfeld-local-build/training-evidence/normal-consistency-cuda-apple-initial-20260921.json')
parent=json.loads(p.read_text());cases={c['name']:c for c in json.loads((CAPTURE/'run-1.json').read_text())}
rows=[];count=raw=outside=0
for c in parent['cases']:
    if eligibility(cases[c['name']]) or c['refused']:continue
    predicted,_,_=applications(cases[c['name']],MODELS['separate_rn']);differences=[]
    for record in c['outputs']:
        index=record['application']-1
        for field in ('normal','depth','alpha','loss','diagnostic'):
            want=record[('diagnostics' if field=='diagnostic' else field)+'Bits'];got=predicted[index][field]
            if len(want)!=len(got):raise ValueError('shape mismatch')
            for i,(a,b) in enumerate(zip(got,want)):
                count+=1;okay=acceptable(value(a),value(b),POLICY[field]);outside+=not okay;raw+=a!=b
                if a!=b or not okay:differences.append({'application':index+1,'field':field,'index':i,'cpu_model_bits':a,'stored_apple_bits':b,'within_frozen_field_policy':okay})
    rows.append({'name':c['name'],'differences':differences})
out=ROOT/'validation-v2/stored-apple-model.json'
if out.exists():raise ValueError('preserve old report')
dump(out,{'authority':'Offline CPU hypothesis compared with stored original actual Apple report; no new Apple execution','source_report':str(p),'source_report_sha256':sha(p),'components':count,'raw_differences':raw,'outside_field_policy':outside,'cases':rows})
print('stored Apple comparison:',count,'components',raw,'raw differences',outside,'outside policy')
