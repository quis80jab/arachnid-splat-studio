#!/usr/bin/env python3
"""Before/after default-path comparison: deterministic parts must be bit-identical,
launch-dependent parts (CAS float accumulation in raster/depth backward) are compared
against the before-binary's own launch-to-launch envelope."""
import json,struct,sys,hashlib
E='/Users/ben/work/lichtfeld-normal-wiring-staging/evidence-v1/'
def beats(name):
    return [json.loads(l) for l in open(E+name+'.log') if l.startswith('{') and json.loads(l).get('stage')=='train']
def report(name): return json.load(open(E+name+'/report.json'))
def vals(name):
    raw=open(E+name+'/trained.ply','rb').read().split(b'end_header\n',1)[1]; return struct.unpack('<%df'%(len(raw)//4),raw)
def envelope(a,b):
    x,y=vals(a),vals(b); d=[abs(p-q) for p,q in zip(x,y)]
    return {'floats':len(x),'differing':sum(1 for v in d if v>0),'max_abs':max(d)}
out={}
for before,after in [('baseline20-A','after20-A'),('baseline20-B','after20-B')]:
    rb,ra=report(before),report(after); bb,ba=beats(before),beats(after)
    out[before+'~'+after]={
      'heldoutBefore_identical': rb['heldoutBefore']==ra['heldoutBefore'],
      'frame_sequence_identical': [b['frame'] for b in bb]==[b['frame'] for b in ba],
      'iteration1_loss_identical': bb[0]['loss']==ba[0]['loss'], 'iteration1_loss': [bb[0]['loss'],ba[0]['loss']],
      'report_keys_identical': sorted(rb.keys())==sorted(ra.keys()),
      'report_nonmetric_fields_identical': all(rb[k]==ra[k] for k in rb if k not in ('heldoutAfter','seconds','buildIdentity','peakBufferBytes')),
      'ply_envelope_before_vs_after': envelope(before,after)}
out['launch_envelope_before_A_vs_B']=envelope('baseline20-A','baseline20-B')
out['launch_envelope_after_A_vs_B']=envelope('after20-A','after20-B')
try:
    rb,ra=report('before1'),report('after1'); bb,ba=beats('before1'),beats('after1')
    out['one_iteration']={'iteration1_loss_identical':bb[0]['loss']==ba[0]['loss'],'heldoutBefore_identical':rb['heldoutBefore']==ra['heldoutBefore'],
        'heldoutAfter_before':rb['heldoutAfter'],'heldoutAfter_after':ra['heldoutAfter'],'ply_envelope':envelope('before1','after1'),
        'ply_sha256':[hashlib.sha256(open(E+n+'/trained.ply','rb').read()).hexdigest() for n in ('before1','after1')]}
except FileNotFoundError: pass
json.dump(out,open(E+'default-path-comparison.json','w'),indent=2); print(json.dumps(out,indent=2))
