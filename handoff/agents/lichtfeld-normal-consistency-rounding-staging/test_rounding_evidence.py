"""CPU-only, immutable-evidence checks. No GPU imports, sessions or remote actions."""
import hashlib,itertools,json,math,random,unittest
from fractions import Fraction
from arithmetic_model import ROOT,CAPTURE,Ops,bits,value,ftz,fma,sample,gradients,add,mul

def rounded_fraction(x):
    # Exact rational -> IEEE binary32, ties-to-even, followed by CUDA-style FTZ.
    if x==0:return 0
    negative=x<0;x=abs(x)
    e=x.numerator.bit_length()-x.denominator.bit_length()
    if x<Fraction(2)**e:e-=1
    shift=max(e-23,-149);scaled=x/Fraction(2)**shift
    q,rem=divmod(scaled.numerator,scaled.denominator)
    if 2*rem>scaled.denominator or (2*rem==scaled.denominator and q&1):q+=1
    if e>127 or q==1<<24 and e==127:return (0x80000000 if negative else 0)|0x7f800000
    rounded=Fraction(q)*Fraction(2)**shift
    out=bits(float(-rounded if negative else rounded))
    return out&0x80000000 if out&0x7f800000==0 else out

class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs=[json.loads((CAPTURE/f'run-{i}.json').read_text()) for i in (1,2)]
    def test_source_inputs_immutable(self):
        for f in json.loads((ROOT/'source-evidence/manifest.json').read_text())['files']:
            if 'copy' in f:path=ROOT/f['copy']
            else:path=__import__('pathlib').Path(f['original'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),f['sha256'],str(path))
    def test_fused_model_independent_exact_rational(self):
        rng=random.Random(0x02f4087)
        for _ in range(4096):
            a,b,c=[ftz(value(rng.getrandbits(32))) for _ in range(3)]
            if not all(map(math.isfinite,(a,b,c))):continue
            expected=rounded_fraction(Fraction(a)*Fraction(b)+Fraction(c))
            actual=bits(fma(a,b,c))
            if (expected&0x7fffffff)==0 and (actual&0x7fffffff)==0:continue
            self.assertEqual(actual,expected,(a,b,c))
    def test_cancellation_is_not_generic_zero(self):
        e=value(0x358637bd);r=1.5
        separate=add(mul(e,r),-mul(e,r));fused=fma(e,r,-mul(e,r))
        self.assertEqual(bits(separate),0)
        self.assertNotEqual(bits(fused)&0x7fffffff,0)
        self.assertEqual(bits(fused),rounded_fraction(Fraction(e)*Fraction(r)-Fraction(mul(e,r))))
    def test_all_isolated_active_cuda_words(self):
        checks=0
        for run in self.runs:
            for c in run:
                if c['route']!=1 or c['isolate_center']==2:continue
                s=sample(c,c['isolate_center'],Ops(1,0,0,0));g=gradients(s,value(c['finals_bits'][4]),Ops(1,0,0,0))
                self.assertEqual(c['gradient_authority'],1)
                for j,receiver in enumerate(s['nb']):
                    self.assertEqual(bits(g['gd'][j]),c['grad_depth_bits'][receiver])
                    self.assertEqual(bits(g['ga'][j]),c['grad_alpha_bits'][receiver]);checks+=2
        self.assertEqual(checks,48)
    def test_boundary_membership(self):
        c=next(x for x in self.runs[0] if x['name']=='cross_boundary_near')
        baseline=sum(sample(c,i,Ops()) is not None for i in range(c['width']*c['height']))
        candidate=sum(sample(c,i,Ops(1)) is not None for i in range(c['width']*c['height']))
        self.assertEqual(baseline,50);self.assertEqual(candidate,62);self.assertEqual(value(c['finals_bits'][2]),62)
    def test_unchanged_two_policies_are_disjoint(self):
        c=next(x for x in self.runs[0] if x['name']=='small_depth_exact_seeded')
        source=value(c['grad_depth_bits'][14]);mathematical=value(c['seed_depth_bits'][14])
        source_r=5e-7+1e-4*abs(source);math_r=5e-7+1e-4*abs(mathematical)
        self.assertGreater(abs(source-mathematical),source_r+math_r)
        self.assertEqual(bits(source),0xbca4211d)
    def test_patch_is_bounded(self):
        for name in ('normal_consistency.slang','normal_prior_depth.slang'):
            baseline=(ROOT/'source-evidence/native/src/training/vulkan/shaders'/name).read_text()
            candidate=(ROOT/name).read_text().replace('#include "normal_depth_tangent.slangh"\n','')
            candidate=candidate.replace('source_depth_tangent(s.e[0],ray(x+1,y),s.e[1],ray(x-1,y))','difference(scaled(ray(x+1,y),s.e[0]),scaled(ray(x-1,y),s.e[1]))')
            candidate=candidate.replace('source_depth_tangent(s.e[2],ray(x,y+1),s.e[3],ray(x,y-1))','difference(scaled(ray(x,y+1),s.e[2]),scaled(ray(x,y-1),s.e[3]))')
            self.assertEqual(candidate,baseline)
        helper=(ROOT/'normal_depth_tangent.slangh').read_text()
        self.assertNotIn('if(',helper);self.assertNotIn('pc.',helper)
    def test_parent_gate_unchanged(self):
        report=json.loads(__import__('pathlib').Path('/Users/ben/work/lichtfeld-local-build/training-evidence/normal-consistency-cuda-apple-initial-20260921.json').read_text())
        self.assertEqual((report['checks'],report['failures']),(162022,5328))
        self.assertEqual(report['tolerances']['depth'],[5e-7,1e-4])

if __name__=='__main__':unittest.main(verbosity=2)
