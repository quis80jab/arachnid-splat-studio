"""Offline synthetic/process-boundary checks; never starts the native trainer."""
import copy
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import artifact_checks as a
import harness as h

SCRATCH=h.ROOT/'offline-tests';SCRATCH.mkdir(exist_ok=True)

def synthetic_checkpoint():
    # Independent authored byte fixture for the parser, not a saved native run.
    arrays=[];payload=b''
    for name in a.GROUPS:
        values=a.SEED[name]
        for prefix in ('scene.','m.','v.'):
            arrays.append(dict(name=prefix+name,count=len(values)))
            payload+=struct.pack('<'+'f'*len(values),*(values if prefix=='scene.' else [0.]*len(values)))
    meta=dict(format='lichtfeld.mac.fp32.experimental',pinned_ref=a.PIN,iteration=2,
              random_state={'mt19937_64':' '.join(str(i) for i in range(1,313))},schedule_state={},
              scene=dict(count=1,sh_degree=0,sh_slots=0,center=[0.,0.,3.],radius=1.),encoding='float32-le',arrays=arrays)
    raw=h.encode(meta);body=struct.pack('<8sIIQQ',b'LFVKCP01',1,32,len(raw),len(payload))+raw+payload
    return body+struct.pack('<I',zlib.crc32(body))

def reframe(raw,mutate):
    n=struct.unpack_from('<Q',raw,16)[0];meta=a.strict_json(raw[32:32+n]);mutate(meta)
    data=h.encode(meta);body=raw[:16]+struct.pack('<QQ',len(data),len(raw)-36-n)+data+raw[32+n:-4]
    return body+struct.pack('<I',zlib.crc32(body))

class Artifacts(unittest.TestCase):
    def test_authored_parser(self):
        cp=a.checkpoint(synthetic_checkpoint());self.assertEqual(cp['metadata']['iteration'],2)
        for g in a.GROUPS:self.assertEqual(cp['words']['scene.'+g],struct.pack('<'+'f'*len(a.SEED[g]),*a.SEED[g]))
    def test_every_truncation_and_crc(self):
        raw=synthetic_checkpoint()
        for n in range(len(raw)):
            with self.assertRaises(ValueError):a.checkpoint(raw[:n])
        bad=bytearray(raw);bad[-5]^=1
        with self.assertRaisesRegex(ValueError,'CRC32'):a.checkpoint(bad)
        with self.assertRaises(ValueError):a.checkpoint(raw+b'x')
    def test_strict_header_lengths(self):
        raw=synthetic_checkpoint()
        for at,fmt,value in ((8,'I',2),(12,'I',31),(16,'Q',1<<63),(24,'Q',1<<63)):
            b=bytearray(raw);struct.pack_into('<'+fmt,b,at,value)
            with self.assertRaises(ValueError):a.checkpoint(b)
    def test_schema_order_shapes(self):
        for mutate in (lambda m:m.update(extra=True),lambda m:m['arrays'].reverse(),lambda m:m['arrays'][0].update(count=4),
                       lambda m:m['scene'].update(count=True),lambda m:m['scene'].update(sh_degree=1),
                       lambda m:m['scene'].update(radius=0),lambda m:m['random_state'].update(mt19937_64='1 2'),
                       lambda m:m.update(pinned_ref='a'*40)):
            with self.assertRaises(ValueError):a.checkpoint(reframe(synthetic_checkpoint(),mutate))
    def test_nonfinite_and_negative_variance(self):
        raw=synthetic_checkpoint();n=struct.unpack_from('<Q',raw,16)[0]
        for offset,value in ((32+n,float('nan')),(32+n+6*4,-1.)):
            b=bytearray(raw);struct.pack_into('<f',b,offset,value);struct.pack_into('<I',b,len(b)-4,zlib.crc32(b[:-4]))
            with self.assertRaises(ValueError):a.checkpoint(b)
    def test_strict_json(self):
        for data in (b'{"a":1,"a":2}',b'[NaN]',b'[1e999]',b'['*70+b'0'+b']'*70):
            with self.assertRaises(ValueError):a.strict_json(data)
    def test_ply_schema_and_bits(self):
        props=['x','y','z','nx','ny','nz','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
        header='ply\nformat binary_little_endian 1.0\nelement vertex 1\n'+''.join('property float '+p+'\n' for p in props)+'end_header\n'
        data=header.encode()+struct.pack('<17f',*(a.SEED['xyz']+[0.]*3+a.SEED['sh0']+a.SEED['opacity']+a.SEED['scaling']+a.SEED['rotation']))
        self.assertEqual(a.ply(data)['opacity'],a.f32(1.2))
        for bad in (data[:-1],data+b'\0',data.replace(b'float rot_3',b'float rot_4'),data.replace(b'vertex 1',b'vertex 2')):
            with self.assertRaises(ValueError):a.ply(bad)
    def test_actual_state_auditor_rejects_exit_only_success(self):
        # Authored state/report fixture exercises the auditor, never native evidence.
        case=h.gpu_cases()[-3];cp=a.checkpoint(synthetic_checkpoint());build='a'*64
        # This report remains synthetic; only this field is copied from the
        # byte-bound real state also independently reproduced by the C++ probe.
        cp['metadata']['random_state']['mt19937_64']=(h.ROOT/'offline-correction-v2/genuine-rng.txt').read_text(encoding='ascii')
        recipe=json.loads('{"version":2,"backend":"apple-vulkan-experimental","build_identity":"'+build+'","sampling":"mt19937_64-modulo-training-count","rates":[0.000016,0.0025,0.000125,0.005,0.001,0.025],"adam_beta1":0.9,"adam_beta2":0.999,"adam_epsilon":1e-15,"loss":"l1","ssim_weight":0.0,"depth_weight":0.0,"regularization":{"scaleWeight":0.0,"opacityWeight":0.0,"parameterization":"activated-mean-raw-gradient"},"rasterizer":"vulkan-pinhole","optimizer":"dense-fp32","precision":"fp32-precise","strategy":"fixed-count","refinement":null}')
        cp['metadata']['schedule_state']=dict(dataset_id='b'*64,loss='l1',lr_scale=1.,ssim_weight=0.,recipe=recipe,initial_gaussians=1,
            refinement_windows=0,total_split=0,total_pruned=0,topology_changes=0,topology_events=[])
        caps=dict(buildIdentity=build,pinnedRevision=a.PIN,fullTrainingParity=False,cudaRuntimeRequired=False,productionTraining=False,
                  cudaCheckpointTransfer=False,experimentalTraining=True,unsupported=['masks'])
        metric=[dict(frame='holdout-13x19',mse=.1,ssim=.7)]
        report=dict(status='experimental-complete',fullParity=False,artifactVerified=True,buildIdentity=build,datasetId='b'*64,iteration=2,gaussians=1,
            strategy='fixed-count',loss='l1',ssimWeight=0.,device='synthetic-test-device',bufferBudgetBytes=256*1024*1024,peakBufferBytes=100000,
            heldoutBefore=metric,heldoutAfter=metric)
        progress=[dict(iteration=i,total=2,frame='train-17x15',loss=.5,rgbLoss=.5,depthLoss=0,scaleRegularizationLoss=0,opacityRegularizationLoss=0) for i in (1,2)]
        props=['x','y','z','f_dc_0','f_dc_1','f_dc_2','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3','opacity']
        values=cp['arrays']['scene.xyz']+cp['arrays']['scene.sh0']+cp['arrays']['scene.scaling']+cp['arrays']['scene.rotation']+cp['arrays']['scene.opacity']
        exported=dict(zip(props,values))
        def audit():return a.audit_success(case,build,'b'*64,cp,exported,report,caps,progress)
        with self.assertRaisesRegex(ValueError,'nonzero SH'):audit()
        values=list(cp['arrays']['scene.sh0']);values[0]=a.f32(.401)
        cp['arrays']['scene.sh0']=tuple(values);cp['words']['scene.sh0']=struct.pack('<3f',*values);exported['f_dc_0']=values[0]
        cp['arrays']['m.sh0']=(.01,0.,0.);cp['arrays']['v.sh0']=(.001,0.,0.)
        self.assertIn('sh0',audit()['changed_groups'])
        exported['f_dc_0']+=1
        with self.assertRaisesRegex(ValueError,'PLY/checkpoint'):audit()
        exported['f_dc_0']=values[0];cp['metadata']['schedule_state']['recipe']['adam_epsilon']=1e-12
        with self.assertRaisesRegex(ValueError,'saved recipe'):audit()
    def test_false_capability_claims(self):
        caps=dict(buildIdentity='a'*64,pinnedRevision=a.PIN,fullTrainingParity=False,cudaRuntimeRequired=False,productionTraining=False,
                  cudaCheckpointTransfer=False,experimentalTraining=True,unsupported=['masks'])
        a.capabilities(caps,'a'*64)
        for k in ('fullTrainingParity','cudaCheckpointTransfer','productionTraining'):
            bad=dict(caps);bad[k]=True
            with self.assertRaises(ValueError):a.capabilities(bad,'a'*64)

class Fixtures(unittest.TestCase):
    def test_closed_workload(self):
        cases=h.gpu_cases();self.assertEqual(len(cases),17);self.assertEqual(len({c['name'] for c in cases}),17)
        self.assertEqual({c['lambda'] for c in cases},{0.,.2,1.});self.assertEqual({c['rgb'] for c in cases},{'float32','uint8'})
        self.assertEqual({c['mode'] for c in cases},{None,'none','segment','ignore','segment-and-ignore','alpha-consistent'})
        self.assertEqual(len(h.CPU_CASES),32)
    def test_prepared_float_byte_agreement(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            root=Path(temp)
            for c in h.gpu_cases():
                d=root/c['name'];obj=h.dataset(d,c)
                self.assertEqual([(f['camera']['width'],f['camera']['height']) for f in obj['frames']],[(17,15),(13,19)])
                for f in obj['frames']:
                    rgb=(d/f['rgb']).read_bytes();self.assertEqual(a.sha(rgb),f['sha256'])
                    if 'rgb8' in f:self.assertEqual(rgb,struct.pack('<'+'f'*len((d/f['rgb8']).read_bytes()),*(v/255 for v in (d/f['rgb8']).read_bytes())))
    def test_refusal_fixtures(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            for name,_ in h.CPU_CASES:
                d=Path(temp)/name;args=h.cpu_fixture(d,name);self.assertTrue((d/'dataset.json').is_file())
                self.assertIn('--loss',args)
                if name=='l2':self.assertNotIn('--ssim-weight',args)
                if name=='symlink':self.assertTrue((d/'0.mask').is_symlink())
                if name=='hardlink':self.assertEqual((d/'0.mask').stat().st_nlink,2)
    def test_stable_file_refuses_links_growth(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            p=Path(temp)/'file';p.write_bytes(b'payload');proof,raw=h.stable_file(p);self.assertEqual(proof['sha256'],a.sha(raw))
            with self.assertRaises(ValueError):h.stable_file(p,2)
            alias=Path(temp)/'link';alias.symlink_to(p.name)
            with self.assertRaises(ValueError):h.stable_file(alias)
            alias.unlink();os.link(p,alias)
            with self.assertRaises(ValueError):h.stable_file(p)
    def test_runtime_native_512_observation_bound(self):
        # Matches actual runtime_libraries.hpp's 512-image bound, separate from
        # its much smaller file-backed dependency count.
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            binary=Path(temp)/'binary';binary.write_bytes(b'x');binding={**h.proof(binary),'buildIdentity':'a'*64}
            obj=dict(schema='apple-runtime-files-v1',buildIdentity='a'*64,pinnedRevision=a.PIN,gpuInitialized=False,runtimeAttested=False,resumeAuthorized=False,
                     roots={'executable':temp},files=[{'root':'executable','relative':'binary','bytes':1}],
                     startupLibraries=dict(schema='apple-startup-libraries-v1',phase='pre-gpu',loadedImageBytesHashed=False,images=[{} for _ in range(512)]))
            result=dict(reason='exit',returncode=0,stderr='',stdout=json.dumps(obj))
            self.assertEqual(len(h.runtime_proof(result,binding)['proofs']),1)
            obj['startupLibraries']['images'].append({});result['stdout']=json.dumps(obj)
            with self.assertRaisesRegex(ValueError,'startup observation schema'):h.runtime_proof(result,binding)
    def test_unbound_no_execute(self):
        with patch.object(h,'verify_prepared',return_value={'binary':None}):
            with self.assertRaisesRegex(ValueError,'unbound'):h.execute(h.ROOT,'x','gpu',True)
        with self.assertRaisesRegex(ValueError,'authorization'):h.execute(h.ROOT,'x','cpu',False)

class Processes(unittest.TestCase):
    def child(self,code,timeout=2):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            return h.child([str(Path(sys.executable).resolve()),'-c',code],dict(os.environ),timeout,Path(temp))
    def test_real_small_cpu_process(self):
        r=self.child('print("synthetic-process-test")');self.assertEqual(r['returncode'],0);self.assertTrue(r['leaderReaped'] and r['ownedGroupGone'])
    def test_specific_refusal(self):
        r=self.child('import sys;sys.stderr.write(\'{"status":"failed","message":"expected guard"}\\n\');sys.exit(2)')
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            h.check_refusal(r,'expected guard',Path(temp)/'absent')
            with self.assertRaises(ValueError):h.check_refusal(r,'other guard',Path(temp)/'absent')
            (Path(temp)/'absent').mkdir()
            with self.assertRaises(ValueError):h.check_refusal(r,'expected guard',Path(temp)/'absent')
    def test_driver_failure_not_semantic_pass(self):
        r=dict(reason='exit',returncode=2,stdout='',stderr='{"status":"failed","message":"vkCreateInstance failed"}\n')
        with self.assertRaisesRegex(ValueError,'message mismatch'):h.check_refusal(r,'checksum',Path('/absent'))
    def test_timeout_cleanup(self):
        r=self.child('import time;time.sleep(10)',.15);self.assertEqual(r['reason'],'timeout');self.assertTrue(r['leaderReaped'] and r['ownedGroupGone'])
    def test_output_limit_cleanup(self):
        r=self.child('import sys;sys.stdout.write("x"*1000000);sys.stdout.flush()');self.assertEqual(r['reason'],'output-limit')
        self.assertLessEqual(len(r['stdout']),h.LIMITS['stdout_bytes']);self.assertTrue(r['ownedGroupGone'])
    def test_invalid_utf8_still_returns_cleanup_proof(self):
        r=self.child('import os;os.write(1,bytes([255,254]))')
        self.assertFalse(r['outputUTF8Valid']);self.assertTrue(r['leaderReaped'] and r['ownedGroupGone'])
    def test_owned_child_group_cleanup(self):
        r=self.child('import subprocess,sys,time;subprocess.Popen([sys.executable,"-c","import time;time.sleep(10)"]);time.sleep(10)',.2)
        self.assertEqual(r['reason'],'timeout');self.assertTrue(r['leaderReaped'])
        # A surviving/orphan group must never be reported as released; OS zombie
        # timing can differ, so don't invent a success from leader reaping alone.
        self.assertEqual(r['ownedGroupGone'],h.group_exists(r['pid']) is False)

if __name__=='__main__':unittest.main(verbosity=2)
