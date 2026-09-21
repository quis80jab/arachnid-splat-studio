"""Authored input WORDS only. No synthetic device output is generated here."""
import copy
import math
from primitive_normal_common import *

def fixture(name,n=1,mode=0,zero=False):
    c=dict(name=name,n=n,mode=mode,applications=1,native_forward_refusal=0,native_backward_refusal=0)
    c.update({k:[] for k in INPUTS})
    for i in range(n):
        s=[-2.,-1.,0.];s=s[i%3:]+s[:i%3]
        q=[1.,f32(.2+.01*(i%7)),f32(-.3-.03*(i%5)),.1]
        p=[f32(-2+.012*(i%11)),.7,3.]
        g=[.3,f32(-.2+.01*(i%13)),.4]
        m=[f32(.01*(((j+3*i)%11)-5)) for j in range(9)]
        for key,v in [('scales_bits',s),('quaternion_bits',q),('means_bits',p),('grad_normal_bits',g),('matrix_bits',m)]:c[key]+=list(map(bits,v))
        c['tiles_words'] += [0 if i%7==6 else 1,0]
    c['camera_bits']=list(map(bits,[1,0,0,0,0,1,0,0,0,0,1,0]));c['center_bits']=[0]*3
    c['seed_normal_bits']=[bits(17)]*(3*n)
    c['seed_quaternion_bits']=[0 if zero else bits(.03)]*(4*n)
    if not zero:c['seed_quaternion_bits'][0]=0x80000000
    return c

def inputs():
    cases=[]
    def add(c):check_case(c);cases.append(c);return c
    def row(c,key,values,index=0):
        a=list(map(bits,values));c[key][len(a)*index:len(a)*(index+1)]=a
    def single(name,q=(1,0,0,0),s=(0,1,2),p=(-1,0,0),g=(.3,-.2,.4),mode=0):
        c=fixture(name,mode=mode)
        for k,a in [('quaternion_bits',q),('scales_bits',s),('means_bits',p),('grad_normal_bits',g)]:row(c,k,a)
        return c
    for n in (1,3,31,32,33,255,256,257,1025):
        for mode in (0,1):add(fixture(f'ordinary_n{n}_mode{mode}',n,mode))
    for s,name in [((-2,-1,0),'x'),((0,-2,-1),'y'),((-1,0,-2),'z'),((-1,-1,0),'xy'),((-1,0,-1),'xz'),((0,-1,-1),'yz'),((0,0,0),'xyz'),((22,21,23),'cap_vs_raw'),((20,21,22),'cap_equal'),((value(0x00800000),0,value(0x00800000)),'activation_rounds_one'),((0,value(bits(-1)+1),-1),'near_y'),((0,-1,value(bits(-1)+1)),'near_z')]:
        for mode in (0,1):add(single('argmin_'+name+'_mode'+str(mode),s=s,p=(0,0,0),mode=mode))
    for name,q in [('nonunit',(2,0,0,0)),('negative',(-2,0,0,0)),('general',(.3,.5,-.2,.8)),('half_turn',(0,0,0,1)),('large',(1e8,-2e8,3e8,1e8))]:
        c=single('quat_'+name,q=q);c['camera_bits']=list(map(bits,[0,-1,0,7,1,0,0,-9,0,0,1,3]));c['center_bits']=list(map(bits,[.2,-.3,.1]));add(c)
    for mode in (0,1):
        c=single('large_quat_zero_seed_mode'+str(mode),q=(2**40,0,0,0),g=(0,1,0),mode=mode);c['seed_quaternion_bits']=[0]*4;c['matrix_bits']=[0]*9;add(c)
        c=single('floor_band_sign_flip_mode'+str(mode),q=(0,.0002,0,0),s=(0,-1,1),p=(0,1,0),g=(1,0,1),mode=mode);add(c)
    for name,word in [('gate_below',bits(.0001)),('gate_above',bits(.0001)+1),('back_floor_below',bits(math.sqrt(1e-7))-1),('back_floor_near',bits(math.sqrt(1e-7))),('back_floor_above',bits(math.sqrt(1e-7))+1)]:
        c=single(name,q=(0,value(word),0,0),s=(0,-1,1),p=(0,1,0),g=(1,0,1));
        if name=='gate_below':c['native_forward_refusal']=c['native_backward_refusal']=1
        add(c)
    for name,p in [('negative',(-1,0,0)),('positive',(1,0,0)),('zero',(0,0,0)),('negative_zero',(-0.,-0.,-0.)),('one_negative_zero',(-0.,0,0)),('minnormal',(value(0x00800000),0,0))]:add(single('facing_'+name,p=p))
    # A branch-conditioning observation, not a case-specific numerical exemption.
    add(single('facing_cancellation',q=(.5,.5,.5,.5),s=(0,1,2),p=(1,0,-1)))
    for mode in (0,1):
        c=single('clamp_order_mode'+str(mode),g=(0,10000,0),mode=mode);c['matrix_bits']=[0]*9;c['matrix_bits'][3]=bits(-9000);add(c)
        c=single('saturation_mode'+str(mode),g=(0,10000,0),mode=mode);c['matrix_bits']=[0]*9;add(c)
        c=fixture('two_applications_mode'+str(mode),3,mode);c['applications']=2;add(c)
    add(single('zero_normal_adjoint',g=(0,0,0)))
    c=single('high_uint64_visibility');c['tiles_words']=[0,1];add(c)
    c=single('camera_nonorthogonal');c['camera_bits']=list(map(bits,[2,0,0,9,0,3,0,-4,0,0,.5,7]));add(c)
    c=single('camera_translation_unused');c['camera_bits'][3]=bits(999);c['camera_bits'][7]=bits(-555);c['camera_bits'][11]=bits(333);add(c)
    c=single('forward_nan_seed_is_overwritten');c['seed_normal_bits'][0]=0x7fc00321;add(c)
    c=single('invisible_zero_quaternion',q=(0,0,0,0));c['tiles_words']=[0,0];add(c)
    c=single('invisible_invalid_bits',q=(0,0,0,0));c['tiles_words']=[0,0];c['scales_bits'][0]=0x7fc12345;c['seed_normal_bits'][0]=0x7fc00321;c['seed_quaternion_bits'][0]=0x80000001;add(c)
    c=single('visible_zero_quaternion',q=(0,0,0,0));c['native_forward_refusal']=c['native_backward_refusal']=1;add(c)
    for key in ('scales_bits','quaternion_bits','means_bits','camera_bits','center_bits','grad_normal_bits','matrix_bits','seed_quaternion_bits'):
        for name,word in [('nan',0x7fc12345),('inf',0x7f800000),('subnormal',1)]:
            c=fixture('strict_refusal_'+key+'_'+name,3,1);c[key][-1]=word;c['native_backward_refusal']=1
            if key in ('scales_bits','quaternion_bits','means_bits','camera_bits','center_bits'):c['native_forward_refusal']=1
            add(c)
    for name,q in [('quat_overflow',(1e30,0,0,0)),('quat_component_underflow',(1,1e-30,0,0))]:
        c=single(name,q=q);c['native_forward_refusal']=c['native_backward_refusal']=1;add(c)
    for name,s in [('variance_underflow',(-100,0,1)),('exponent_overflow',(-value(0x7f7fffff),0,1))]:
        c=single(name,s=s);c['native_forward_refusal']=c['native_backward_refusal']=1;add(c)
    c=single('view_subtraction_overflow',p=(value(0x7f7fffff),0,0));c['center_bits'][0]=0xff7fffff;c['native_forward_refusal']=c['native_backward_refusal']=1;add(c)
    c=single('adjoint_transform_overflow',g=(value(0x7f7fffff),)*3);c['camera_bits'][0]=bits(100);c['native_backward_refusal']=1;add(c)
    c=single('accumulator_overflow',g=(0,1e38,0));c['seed_quaternion_bits'][3]=0x7f7fffff;c['native_backward_refusal']=1;add(c)
    assert len(cases)<=MAX_CASES and len({c['name'] for c in cases})==len(cases)
    for c in cases:c['input_sha256']=sha(canonical(c))
    return cases
