"""Fault-injected SSH/SCP boundary tests. No test starts a real trainer."""
import base64
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import time
import struct
import sys
import tarfile
import tempfile
import unittest
import uuid
from unittest.mock import Mock, patch
import zlib

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import reconstruct_v2_worker as w


# Representative rows from the idle RTX 2080 WDDM probe, including Windows apps
# omitted by the legacy remote allowlist. Per-process memory is unavailable.
DESKTOP_APPS = [f'{pid}, {name}, [N/A]' for pid,name in enumerate([
    r'C:\Windows\System32\LogonUI.exe',
    r'C:\Windows\System32\dwm.exe',
    r'C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\SearchApp.exe',
    r'C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\SearchApp.exe',
    r'C:\Windows\SystemApps\MicrosoftWindows.Client.CBS_cw5n1h2txyewy\TextInputHost.exe',
    r'C:\Windows\SystemApps\Microsoft.Windows.StartMenuExperienceHost_cw5n1h2txyewy\StartMenuExperienceHost.exe',
    r'C:\Windows\SystemApps\Microsoft.LockApp_cw5n1h2txyewy\LockApp.exe',
    r'C:\Windows\explorer.exe',
    r'C:\Program Files\WindowsApps\Microsoft.MicrosoftOfficeHub_19.2609.37021.0_x64__8wekyb3d8bbwe\M365Copilot.exe',
    r'C:\Windows\SystemApps\ShellExperienceHost_cw5n1h2txyewy\ShellExperienceHost.exe',
    r'C:\Program Files\WindowsApps\AdobeNotificationClient_6.0.0.1_x86__enpm4xejd91yc\AdobeNotificationClient.exe',
    r'C:\Program Files\WindowsApps\Microsoft.549981C3F5F10_4.2308.1005.0_x64__8wekyb3d8bbwe\Cortana.exe',
    r'C:\Windows\ImmersiveControlPanel\SystemSettings.exe',
    r'C:\Program Files\Epic Games\Launcher\Portal\Binaries\Win64\EpicGamesLauncher.exe',
    r'C:\Program Files\Epic Games\Launcher\Portal\Extras\Overlay\EOSOverlayRenderer-Win64-Shipping.exe',
],1000)]


def capability_probe():
    return {'executableSha256':w.BINARY_SHA,'version':'LichtFeld Studio v0.5.3 (d8c50c6a)',
            'nativeGuardianCompiled':True,'idle':True,'apps':[],
            'gpu':{'name':'NVIDIA GeForce RTX 2080','driver':'610.88',
                   'memoryMiB':8192,'usedMemoryMiB':178,'utilizationPercent':0}}


def guard_parity_cases():
    """Shared fixtures for offline policy tests and a read-only PS classifier check."""
    cases=[]
    def add(name,expected,*,apps=DESKTOP_APPS,gpu=None):
        probe=capability_probe();probe['apps']=apps
        if gpu is not None: probe['gpu'].update(gpu)
        cases.append({'name':name,'probe':probe,'expectedIdle':expected})
    add('desktop-only',True)
    add('empty',True,apps=[])
    add('quoted-case',True,apps=['42, "c:\\WINDOWS\\System32\\LOGONUI.EXE", "N/A"'])
    add('thresholds',True,gpu={'usedMemoryMiB':1024,'utilizationPercent':10})
    for name in (w.BINARY,r'C:\Python312\python.exe',r'C:\Tools\unknown.exe',
                 r'C:\Users\ben\LogonUI.exe',r'C:\Windows\System32\dwm.exe:trainer',
                 r'C:\Windows\SystemApps\Untrusted_cw5n1h2txyewy\SearchApp.exe',
                 r'C:\Windows\SystemApps\Microsoft.Windows.Search_cw5n1h2txyewy\LockApp.exe',
                 r'C:\Program Files\WindowsApps\Untrusted_1.2.3.4_x64__8wekyb3d8bbwe\M365Copilot.exe',
                 r'C:\Program Files\WindowsApps\Microsoft.MicrosoftOfficeHub_19.2609.37021.0_x64__evil\M365Copilot.exe',
                 r'C:\Program Files\WindowsApps\Microsoft.MicrosoftOfficeHub_99.0.0.0_x64__8wekyb3d8bbwe\M365Copilot.exe',
                 r'C:\Windows\System32\..\Temp\dwm.exe',
                 r'C:\Windows\System32\LogonUI.exe\payload.exe',
                 r"C:\Windows\System32\LogonUI.exe'; Invoke-Expression 'payload"):
        add(name,False,apps=DESKTOP_APPS+[f'42, {name}, 0 MiB'])
    add('quoted-compute-with-comma',False,apps=['42, "C:\\Jobs, test\\python.exe", 0 MiB'])
    for field,bad in (('usedMemoryMiB',1025),('utilizationPercent',11),('memoryMiB',0),
                      ('usedMemoryMiB',8193),('utilizationPercent',101),('usedMemoryMiB',None),
                      ('usedMemoryMiB',True),('usedMemoryMiB','0'),('name','')):
        add(field+'='+str(bad),False,gpu={field:bad})
    for apps in (None,{},'', [None],['N/A'],['42, , [N/A]'],['42, C:\\Windows\\explorer.exe'],
                 ['4294967296, C:\\Windows\\explorer.exe, [N/A]'],
                 ['42, "C:\\Windows\\explorer.exe, [N/A]'],['42, C:\\Windows\\explorer.exe, "N/A']):
        add('malformed-'+repr(apps),False,apps=apps)
    return cases


def png(width=8,height=2):
    def chunk(kind,data): return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))
            +chunk(b'IDAT',zlib.compress((b'\0'+b'\x20\x40\x60'*width)*height))+chunk(b'IEND',b''))


def fixture(root,steps=3):
    root.mkdir(); dataset=root/'dataset'
    for d in ('images','sparse/0','meta'): (dataset/d).mkdir(parents=True,exist_ok=True)
    names=[f'{i:04d}.png' for i in range(1,9)]
    for name in names: (dataset/'images'/name).write_bytes(png(2,2))
    (dataset/'sparse/0/cameras.bin').write_bytes(struct.pack('<QiiQQdddd',1,1,1,2,2,2.,2.,1.,1.))
    records=b''.join(struct.pack('<i7di',i,1.,0.,0.,0.,0.,0.,0.,1)+name.encode()+b'\0'+struct.pack('<Q',0) for i,name in enumerate(names,1))
    (dataset/'sparse/0/images.bin').write_bytes(struct.pack('<Q',8)+records)
    (dataset/'sparse/0/points3D.bin').write_bytes(struct.pack('<Q',1)+b'\0'*64)
    for name in ('frames','geo'): (dataset/'meta'/f'{name}.json').write_text('{}\n')
    files=[{'path':p.relative_to(dataset).as_posix(),'bytes':p.stat().st_size,'sha256':w.sha(p)} for p in sorted(dataset.rglob('*')) if p.is_file()]
    lookup={f['path']:f for f in files}
    options={'iterations':steps,'maxGaussians':50000,'strategy':'mrnf','depthMode':'off','testEvery':8}
    config=json.loads((w.HERE.parent/'profiles/lichtfeld-v0.5.3.json').read_text())
    config.update(iterations=steps,max_cap=50000,eval_steps=[steps],save_steps=[steps],use_depth_loss=False,enable_eval=True,enable_save_eval_images=True,headless=True,strategy='mrnf',undistort=True)
    w.save(root/'optimization.json',config)
    request={'schema':'arachnid.reconstruction-request/v2','job_kind':'reconstruct_v2','state':'prepared','profileId':w.PROFILE,
             'profile':{'id':w.PROFILE,'available':True,'executableSha256':w.BINARY_SHA,'terminalFormat':'legacy-v0.5.3-text','exportSemantics':'native-final-ply-and-resume'},
             'options':options,'resources':{'timeoutSeconds':1200},'trainer':{'argv':w.trainer_argv(options),'optimizationConfig':config,'optimizationConfigPath':'optimization.json','optimizationConfigSha256':w.sha(root/'optimization.json')},
             'outputs':{'splat':'artifacts/train/scene.ply','checkpoint':'artifacts/train/checkpoints/checkpoint.resume','metrics':'artifacts/train/metrics.csv','log':'artifacts/train.log','exportSemantics':'native-final-ply-and-resume','mesh':None},
             'source':{'id':'capture','bytes':100,'sha256':'f'*64,'clockVerification':{'verified':True}},
             'depth':{'enabled':False,'status':'unavailable'},'thermal':{'enabled':False,'status':'unavailable'},
             'dataset':{'root':'dataset','inventory':files,'summary':{'images':8,'cameras':1,'points3D':1},
                        'calibrationSha256':lookup['sparse/0/cameras.bin']['sha256'],'posesSha256':lookup['sparse/0/images.bin']['sha256'],
                        'evaluation':{'testEvery':8,'indexBase':0,'binaryImageOrder':names,'train':names[1:],'heldout':names[:1],'trainImageIds':list(range(2,9)),'heldoutImageIds':[1]},
                        'frames':[{'imageId':i,'cameraId':1,'name':name,'width':2,'height':2,'timestamp_ns':str(i*1000),'clock':{'domain':'stored-image-header','source':'mcap'},'split':'heldout' if i==1 else 'train','imageSha256':lookup['images/'+name]['sha256']} for i,name in enumerate(names,1)],
                        'initialization':{'kind':'rgb-sfm'},'scale':{'units':'relative'}}}
    w.save(root/'request.json',request)
    return request,root/'request.json',w.sha(root/'request.json')


def output_fixture(root,request,request_sha):
    out=root/'outputs'; (out/'artifacts/train/checkpoints').mkdir(parents=True)
    count=2; steps=request['options']['iterations']
    names=['x','y','z','f_dc_0','f_dc_1','f_dc_2','opacity','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3']
    header='ply\nformat binary_little_endian 1.0\nelement vertex 2\n'+''.join('property float '+n+'\n' for n in names)+'end_header\n'
    row=[0.]*len(names); row[names.index('rot_0')]=1.
    (out/'artifacts/train/scene.ply').write_bytes(header.encode()+struct.pack('<'+'f'*len(row),*row)*count)
    params={'optimization':request['trainer']['optimizationConfig'],'dataset':{'test_every':8,'resize_factor':1}}
    raw=w.canonical(params); body=b'\0'*128
    checkpoint=struct.pack('<IIiIiIQQ',0x4c464b50,1,steps,count,3,0,40+len(body),len(raw))+body+raw
    (out/'artifacts/train/checkpoints/checkpoint.resume').write_bytes(checkpoint)
    (out/'artifacts/train/metrics.csv').write_text(f'iteration,psnr,ssim,time_per_image,num_gaussians\n{steps},20.0,0.7,0.1,{count}\n')
    (out/f'artifacts/train/eval_step_{steps}').mkdir()
    (out/f'artifacts/train/eval_step_{steps}/0.png').write_bytes(png())
    (out/'artifacts/train.log').write_text(f'7 train + 1 val cameras\nCheckpoint saved: scene ({count} Gaussians, iter {steps})\nFinal splats: {count}\nTraining completed in 1.2s (avg 2.5 iter/s)\n')
    (out/'artifacts/exitcode.txt').write_text('0\n')
    w.save(out/'completion.json',{'exitCode':0,'error':None,'treeClosed':True,'requestSha256':request_sha})
    w.save(out/'input-verification.json',{'verified':True,'requestSha256':request_sha})
    w.save(out/'trainer-owner.json',{})
    return out


class FakeBoundary:
    def __init__(self,outputs=None,fail=None,cancel=None):
        self.outputs=outputs; self.fail=fail; self.cancel=cancel; self.calls=[]; self.closed=True; self.task='Absent'; self.run_started=False
        self.archive=None; self.spec=None; self.scripts={}; self.script_upload=None
    def run(self,argv,*,input_bytes=b'',timeout=30,check=lambda:None):
        assert argv[0] in ('ssh','scp') and w.TARGET in ' '.join(argv)
        if argv[0]=='ssh':
            action=re.search(r"\} -Action '([^']+)' -SpecBase64 '([^']+)'",input_bytes.decode())
            name=action[1]; self.spec=json.loads(base64.b64decode(action[2])); self.calls.append(name)
            self.scripts[name]=input_bytes
            if self.fail==name: raise w.WorkerError('Injected network interruption at '+name)
            if self.cancel==name: raise w.Cancelled('Cancellation requested')
            check()
            if name=='probe': result=capability_probe()
            elif name=='initialize': result={'initialized':True}
            elif name=='unpack': result={'verified':True}
            elif name=='start': self.run_started=True; self.task='Ready'; result={'launched':True}
            elif name=='archive':
                self.archive=self.outputs.parent/'outputs.tar.gz'
                with tarfile.open(self.archive,'w:gz') as tar:
                    for p in sorted(self.outputs.rglob('*')):
                        tar.add(p,arcname=p.relative_to(self.outputs).as_posix(),recursive=False)
                result={'sha256':w.sha(self.archive),'bytes':self.archive.stat().st_size}
            else:
                if name in ('cancel','cleanup'): self.closed=True
                if name=='cleanup': self.task='Absent'
                completion=json.loads((self.outputs/'completion.json').read_text()) if self.outputs and self.run_started else None
                result={'closed':self.closed,'taskState':self.task,'completion':completion,'logTail':'Training 3/3 | Loss: 0.2'}
            return json.dumps({'ok':True,'result':result})
        self.calls.append('download' if argv[-2].startswith(w.TARGET+':') else 'upload')
        name=self.calls[-1]
        if self.fail==name: raise w.WorkerError('Injected transfer interruption')
        if self.cancel=='signal-'+name: __import__('os').kill(__import__('os').getpid(),signal.SIGTERM)
        if self.cancel==name: raise w.Cancelled('Cancellation requested')
        check()
        if name=='download': shutil.copyfile(self.archive,argv[-1])
        elif Path(argv[-2]).name=='reconstruct_v2_remote.ps1': self.script_upload=Path(argv[-2]).read_bytes()
        return ''


class CapabilityTests(unittest.TestCase):
    def setUp(self):
        self.live=self.enterContext(patch.object(w.CommandBoundary,'run',side_effect=AssertionError('Live command forbidden in capability tests')))
        self.local=self.enterContext(patch.object(w,'local_tailscale_status',side_effect=AssertionError('Implicit local status forbidden')))
        self.probe=capability_probe()
        self.remote=Mock()
        self.remote.call.return_value=self.probe
    def capability(self,**kwargs):
        value=w.capabilities(self.remote,**kwargs)
        self.remote.call.assert_called_with('probe',timeout=35)
        self.live.assert_not_called()
        self.local.assert_not_called()
        return value
    def test_desktop_only_wddm_probe_is_available_without_losing_evidence(self):
        self.probe.update(idle=False,apps=DESKTOP_APPS.copy())
        value=self.capability()
        self.assertTrue(value['available']); self.assertIsNone(value['reason'])
        self.assertEqual(value['gpu'],self.probe['gpu']); self.assertEqual(value['binarySha256'],w.BINARY_SHA)
        self.assertTrue(value['probe']['idle']); self.assertFalse(value['probe']['reportedIdle'])
        self.assertEqual(len(value['probe']['desktopProcesses']),15)
        self.assertEqual(value['probe']['blockingProcesses'],[])
        self.assertEqual(value['probe']['apps'],DESKTOP_APPS); self.assertFalse(self.probe['idle'])
        self.assertEqual(self.remote.call.call_count,1)
    def test_desktop_paths_are_case_insensitive_and_csv_quoted_paths_are_supported(self):
        self.probe.update(idle=False,apps=['42, "c:\\WINDOWS\\System32\\LOGONUI.EXE", N/A'])
        self.assertTrue(self.capability()['available'])
    def test_compute_and_unknown_processes_block_even_at_zero_utilization(self):
        for name in (w.BINARY,r'C:\Python312\python.exe',r'C:\Tools\unknown.exe'):
            for idle in (True,False):
                for memory in ('[N/A]','0 MiB','256 MiB'):
                    with self.subTest(name=name,idle=idle,memory=memory):
                        self.probe.update(idle=idle,apps=DESKTOP_APPS+[f'42, {name}, {memory}'])
                        value=self.capability()
                        self.assertFalse(value['available']); self.assertFalse(value['probe']['idle'])
                        self.assertIn(name,value['reason']); self.assertIn('PID 42',value['reason'])
    def test_desktop_basename_in_untrusted_or_traversing_path_still_blocks(self):
        for name in (r'C:\Jobs\LogonUI.exe',r'C:\Users\ben\dwm.exe',r'C:\Windows\System32\..\Temp\LogonUI.exe','explorer.exe'):
            with self.subTest(name=name):
                self.probe['apps']=[f'42, {name}, [N/A]']
                self.assertFalse(self.capability()['available'])
    def test_probe_and_launch_policy_fixtures_accept_only_explicit_desktop_paths(self):
        for case in guard_parity_cases():
            with self.subTest(case=case['name']):
                self.remote.call.return_value=case['probe']
                self.assertEqual(self.capability()['available'],case['expectedIdle'])
    def test_current_remote_policy_must_match_and_agree_with_python_classification(self):
        self.probe.update(apps=DESKTOP_APPS,idlePolicySha256=w.gpu_policy_sha())
        self.assertTrue(self.capability()['available'])
        for change in ({'idlePolicySha256':'0'*64},{'idle':False},
                       {'apps':DESKTOP_APPS+[f'42, {w.BINARY}, 0 MiB']}):
            with self.subTest(change=change):
                self.remote.call.return_value={**self.probe,**change}
                value=self.capability()
                self.assertFalse(value['available']);self.assertIn('mismatch',value['reason'])
    def test_quoted_compute_path_with_comma_is_not_misparsed_as_desktop(self):
        self.probe['apps']=['42, "C:\\Jobs, test\\python.exe", 0 MiB']
        value=self.capability()
        self.assertFalse(value['available']); self.assertIn(r'C:\Jobs, test\python.exe',value['reason'])
    def test_busy_telemetry_blocks_desktop_only_and_empty_process_lists(self):
        for apps in ([],DESKTOP_APPS):
            for key,value,reason in (('usedMemoryMiB',1025,'1025 MiB'),('utilizationPercent',11,'11%')):
                with self.subTest(apps=len(apps),key=key):
                    self.probe=capability_probe(); self.probe['apps']=apps; self.probe['gpu'][key]=value
                    self.remote.call.return_value=self.probe
                    result=self.capability()
                    self.assertFalse(result['available']); self.assertIn(reason,result['reason'])
    def test_existing_idle_thresholds_are_inclusive(self):
        self.probe.update(idle=False,apps=DESKTOP_APPS)
        self.probe['gpu'].update(usedMemoryMiB=1024,utilizationPercent=10)
        self.assertTrue(self.capability()['available'])
    def test_missing_nonfinite_and_impossible_gpu_telemetry_fails_closed(self):
        for key in ('memoryMiB','usedMemoryMiB','utilizationPercent'):
            for bad in (None,True,'0',float('nan'),float('inf'),-1):
                with self.subTest(key=key,bad=bad):
                    self.remote.call.return_value={**self.probe,'gpu':{**self.probe['gpu'],key:bad}}
                    value=self.capability()
                    self.assertFalse(value['available']); self.assertIn('unverifiable',value['reason'])
        for patch_gpu in ({'memoryMiB':0},{'usedMemoryMiB':8193},{'utilizationPercent':101},{'name':''}):
            with self.subTest(patch_gpu=patch_gpu):
                self.remote.call.return_value={**self.probe,'gpu':{**self.probe['gpu'],**patch_gpu}}
                self.assertFalse(self.capability()['available'])
    def test_missing_or_malformed_process_evidence_never_reports_available(self):
        for apps in (None,'',{},[None],['N/A'],['42, C:\\Windows\\explorer.exe'],
                     ['x, C:\\Windows\\explorer.exe, [N/A]'],['0, C:\\Windows\\explorer.exe, [N/A]'],
                     ['42, , [N/A]'],['42, C:\\Windows\\explorer.exe, garbage'],
                     ['42, "C:\\Windows\\explorer.exe, [N/A]']):
            with self.subTest(apps=apps):
                self.probe['apps']=apps
                value=self.capability()
                self.assertFalse(value['available']); self.assertIn('unverifiable',value['reason'])
    def test_idle_boolean_and_unexplained_remote_busy_state_fail_closed(self):
        for idle in (None,1,'true',False):
            with self.subTest(idle=idle):
                self.probe['idle']=idle
                value=self.capability()
                self.assertFalse(value['available']); self.assertIn('unverifiable',value['reason'])
        self.probe.update(idle=True,apps=['','  '])
        self.assertTrue(self.capability()['available'])
    def test_binary_and_remote_verification_failures_do_not_trigger_local_diagnostics(self):
        diagnostic=Mock(return_value={'backendState':'NeedsLogin'})
        self.probe['executableSha256']='0'*64
        value=self.capability(local_status=diagnostic)
        self.assertFalse(value['available']); self.assertIn('Pinned executable',value['reason'])
        for reason in ('Pinned executable SHA256 mismatch','GPU process query failed','Invalid remote JSON response'):
            self.remote.call.side_effect=w.WorkerError(reason)
            value=self.capability(local_status=diagnostic)
            self.assertFalse(value['available']); self.assertEqual(value['reason'],reason)
        diagnostic.assert_not_called()
    def test_ssh_failure_on_injected_remote_never_probes_local_tailscale(self):
        self.remote.call.side_effect=w.SSHConnectionError('ssh exited 255: Connection timed out')
        value=self.capability()
        self.assertFalse(value['available']); self.assertEqual(value['reason'],str(self.remote.call.side_effect))
        self.assertNotIn('diagnostics',value)
    def test_injected_needs_login_diagnostic_preserves_raw_ssh_failure_and_adds_action(self):
        raw='ssh exited 255: ssh: connect to host 100.104.95.47 port 22: Operation timed out\n'
        self.remote.call.side_effect=w.SSHConnectionError(raw)
        diagnostic=Mock(return_value={'backendState':'NeedsLogin','AuthURL':'private-url'})
        value=self.capability(local_status=diagnostic)
        self.assertFalse(value['available']); self.assertIsNone(value['gpu']); self.assertEqual(value['reason'],raw)
        self.assertEqual(value['diagnostics'],{'tailscale':{'backendState':'NeedsLogin'}})
        self.assertIn('Tailscale sign-in required',value['hint']); self.assertIn('check GPU again',value['hint'])
        self.assertNotIn('private-url',json.dumps(value)); diagnostic.assert_called_once_with()
    def test_default_remote_uses_local_diagnostic_only_after_ssh_failure(self):
        self.local.side_effect=None; self.local.return_value={'backendState':'NeedsLogin'}
        with patch.object(w,'Remote',return_value=self.remote):
            self.assertTrue(w.capabilities()['available']); self.local.assert_not_called()
            self.remote.call.side_effect=w.SSHConnectionError('Command deadline exceeded: ssh')
            self.assertIn('Tailscale sign-in required',w.capabilities()['hint'])
        self.local.assert_called_once_with(); self.live.assert_not_called()
    def test_running_tailscale_does_not_turn_ssh_failure_into_availability_or_login_advice(self):
        self.remote.call.side_effect=w.SSHConnectionError('ssh exited 255: Permission denied (publickey)')
        value=self.capability(local_status=lambda:{'backendState':'Running'})
        self.assertFalse(value['available']); self.assertNotIn('hint',value)
        self.assertIn('Permission denied',value['reason'])
    def test_local_diagnostic_failure_preserves_original_ssh_reason(self):
        self.remote.call.side_effect=w.SSHConnectionError('ssh exited 255: No route to host')
        for diagnostic in (Mock(side_effect=w.WorkerError('Tailscale status timed out after 2 seconds')),
                           Mock(return_value={}),Mock(return_value=None)):
            with self.subTest(diagnostic=diagnostic):
                value=self.capability(local_status=diagnostic)
                self.assertFalse(value['available']); self.assertEqual(value['reason'],'ssh exited 255: No route to host')
                self.assertNotIn('hint',value); self.assertTrue(value['diagnostics']['tailscale']['error'])


class PowerShellGuardTests(unittest.TestCase):
    def test_probe_and_guardian_invoke_one_shared_guard_with_exact_policy_bytes(self):
        source=w.remote_script_bytes().decode()
        raw,policy=w.load_gpu_policy(source.encode())
        self.assertEqual(policy,w.GPU_IDLE_POLICY)
        self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),w.gpu_policy_sha())
        self.assertEqual(source.count('function Get-GpuAvailability('),1)
        self.assertIn('$policy=$GpuIdlePolicy',source)
        self.assertIn('$policy.desktopPaths -ccontains $processName.ToLowerInvariant()',source)
        self.assertEqual(source.count('function Probe {'),1)
        probe=source.split('function Probe {',1)[1].split('function Check-Spec {',1)[0]
        self.assertIn('$decision=Get-GpuAvailability -Gpu $telemetry -Apps $apps',probe)
        self.assertIn('idle=$decision.idle',probe)
        self.assertIn("if ($Action -eq 'probe') { $answer=Probe }",source)
        guardian=source.split('function Guardian {',1)[1].split('\ntry {\n',1)[0]
        self.assertIn("$probe=Probe\n        if (-not $probe.idle) { throw 'CUDA target busy at launch' }",guardian)
        self.assertLess(guardian.index('$probe=Probe'),guardian.index('$guardian=[ReconstructionJob]::new'))
        self.assertNotIn('[IO.Path]::GetFileName($cells',source)
    def test_guard_integration_preserves_binary_ownership_and_launch_protections(self):
        source=w.remote_script_bytes().decode()
        self.assertIn("if ((Hash $Binary) -cne $BinarySha) { throw 'Pinned executable SHA256 mismatch' }",source)
        probe=source.split('function Probe {',1)[1].split('function Check-Spec {',1)[0]
        self.assertLess(probe.index('Binary-Verified'),probe.index('Get-GpuAvailability'))
        for guard in ('Binary version probe failed','Binary help probe failed','Missing CLI flag','Expected one accessible CUDA GPU','GPU process query failed'):
            self.assertIn(guard,probe)
        self.assertIn("@('reconstruct_v2_remote.ps1',$Spec.remoteSha256)",source)
        self.assertIn('Ensure-Owner; Verify-Inputs; Load-Native; Check-Cancel',source)
        self.assertIn("if ((Hash $SpecPath) -cne $SpecSha256)",source)
        self.assertIn("$actions[0].Arguments -cne $Spec.taskArguments",source)
        self.assertIn('-LogonType Interactive -RunLevel Limited',source)
    def test_missing_invalid_or_changing_shared_policy_refuses_before_ssh(self):
        original=w.remote_script_bytes()
        with self.assertRaisesRegex(w.WorkerError,'Missing or ambiguous'): w.load_gpu_policy(original.replace(b'$GpuIdlePolicyJson =',b'$OtherPolicyJson ='))
        with self.assertRaisesRegex(w.WorkerError,'Invalid shared GPU policy'): w.load_gpu_policy(original.replace(b'"maxUsedMemoryMiB": 1024',b'"maxUsedMemoryMiB": 8192'))
        with self.assertRaisesRegex(w.WorkerError,'Invalid shared GPU policy'): w.load_gpu_policy(original.replace(b'logonui.exe',b'*.exe'))
        fake=FakeBoundary()
        with patch.object(w,'GPU_IDLE_POLICY_JSON','{}'):
            with self.assertRaisesRegex(w.WorkerError,'policy changed'): w.Remote(fake).call('probe')
        self.assertEqual(fake.calls,[])
    def test_only_allowlisted_actions_and_owned_mutations_can_reach_ssh(self):
        fake=FakeBoundary()
        for action in ('guardian','probe; calc.exe','start','initialize'):
            with self.subTest(action=action):
                with self.assertRaises(w.WorkerError): w.Remote(fake).call(action)
        self.assertEqual(fake.calls,[])


class DiagnosticBoundaryTests(unittest.TestCase):
    def test_local_tailscale_status_is_read_only_bounded_and_sanitized(self):
        for code,state in ((0,'Running'),(1,'NeedsLogin')):
            with self.subTest(code=code,state=state):
                run=Mock(return_value=w.subprocess.CompletedProcess([],code,json.dumps({'BackendState':state,'Peer':{'secret':'peer'},'AuthURL':'private-url'}),''))
                self.assertEqual(w.local_tailscale_status(run=run),{'backendState':state})
                run.assert_called_once_with(['tailscale','status','--json'],capture_output=True,text=True,timeout=2,check=False)
    def test_local_status_timeout_missing_cli_and_malformed_json_are_diagnostic_failures(self):
        for exc,reason in ((w.subprocess.TimeoutExpired('tailscale',2),'timed out'),(FileNotFoundError(),'CLI not found')):
            with self.subTest(exc=exc):
                with self.assertRaisesRegex(w.WorkerError,reason): w.local_tailscale_status(run=Mock(side_effect=exc))
        for raw in ('not-json','{}','[]','null','{"BackendState":true}'):
            with self.subTest(raw=raw):
                run=Mock(return_value=w.subprocess.CompletedProcess([],1,raw,'private auth URL'))
                with self.assertRaisesRegex(w.WorkerError,'invalid JSON/state') as caught: w.local_tailscale_status(run=run)
                self.assertNotIn('private auth URL',str(caught.exception))
    def test_only_ssh_transport_exit_255_is_classified_for_tailscale_diagnostics(self):
        for code in (1,255):
            with self.subTest(code=code):
                def spawn(argv,**kwargs):
                    kwargs['stderr'].write(b'original command failure\n'); kwargs['stderr'].flush()
                    return Mock(returncode=code,poll=Mock(return_value=code))
                with patch.object(w.subprocess,'Popen',side_effect=spawn):
                    with self.assertRaises(w.WorkerError) as caught: w.CommandBoundary().run(['ssh',w.TARGET,'read-only-probe'])
                self.assertEqual(isinstance(caught.exception,w.SSHConnectionError),code==255)
                self.assertEqual(str(caught.exception),f'ssh exited {code}: original command failure\n')


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name).resolve()
        self.request,self.path,self.digest=fixture(self.root/'input'); self.out=self.root/'staging'
    def tearDown(self): self.temp.cleanup()
    def rewrite(self): w.save(self.path,self.request); self.digest=w.sha(self.path)
    def run_worker(self,boundary):
        with contextlib.redirect_stdout(io.StringIO()):
            code=w.Worker(self.path,self.digest,self.out,remote=w.Remote(boundary)).execute()
        return code,json.loads((self.out/'result.json').read_text())
    def test_exact_hash_rejects_before_any_command(self):
        self.path.write_bytes(self.path.read_bytes()+b' '); fake=FakeBoundary()
        code,r=self.run_worker(fake)
        self.assertEqual(code,2); self.assertEqual(fake.calls,[]); self.assertTrue(r['remoteCleanup']['confirmed'])
    def test_every_input_hash_checked(self):
        (self.path.parent/'dataset/images/0008.png').write_bytes(b'changed')
        fake=FakeBoundary(); code,r=self.run_worker(fake)
        self.assertEqual(code,2); self.assertFalse(fake.calls); self.assertIn('Input bytes',r['error'])
    def test_unlisted_file_rejected(self):
        (self.path.parent/'dataset/images/extra.png').write_bytes(png())
        with self.assertRaisesRegex(w.WorkerError,'every input'): w.load_request(self.path,self.digest)
    def test_symlink_input_refused(self):
        p=self.path.parent/'dataset/images/0008.png'; p.unlink(); p.symlink_to(self.path.parent/'dataset/images/0001.png')
        with self.assertRaisesRegex(w.WorkerError,'Symlink'): w.load_request(self.path,self.digest)
    def test_profile_command_injection_refused(self):
        self.request['trainer']['argv']+=['&','calc.exe']; self.rewrite()
        fake=FakeBoundary(); self.run_worker(fake); self.assertFalse(fake.calls)
    def test_target_alias_allowlist(self):
        with self.assertRaises(w.WorkerError): w.Worker(self.path,self.digest,self.out,target='scanstation2 & calc')
    def test_split_order_corruption_refused(self):
        self.request['dataset']['evaluation']['heldout']=['0002.png']; self.rewrite()
        with self.assertRaisesRegex(w.WorkerError,'record order'): w.load_request(self.path,self.digest)
    def test_config_hash_corruption_refused(self):
        (self.path.parent/'optimization.json').write_bytes(b'{}\n')
        with self.assertRaisesRegex(w.WorkerError,'config bytes'): w.load_request(self.path,self.digest)
    def test_config_unallowlisted_parameter_refused(self):
        config=self.request['trainer']['optimizationConfig']; config['use_depth_loss']=True
        w.save(self.path.parent/'optimization.json',config)
        self.request['trainer']['optimizationConfigSha256']=w.sha(self.path.parent/'optimization.json'); self.rewrite()
        with self.assertRaisesRegex(w.WorkerError,'pinned profile'): w.load_request(self.path,self.digest)
    def test_complete_fake_execution_is_review_required_and_relative(self):
        self.out.mkdir(); outputs=output_fixture(self.root,self.request,self.digest); fake=FakeBoundary(outputs)
        code,r=self.run_worker(fake)
        self.assertEqual(code,0,r); self.assertEqual(r['qualityStatus'],'review-required'); self.assertTrue(r['remoteCleanup']['confirmed'])
        self.assertEqual(r['sourceDataset'],str(self.path.parent/'dataset')); self.assertEqual(r['requestSha256'],self.digest)
        self.assertIn('train/scene.ply',[a['path'] for a in r['artifacts']]); self.assertFalse(list(self.out.rglob('*.done')))
        self.assertEqual(fake.calls[-1],'cleanup'); self.assertFalse(r['evaluationIdentityEvidence']['exactRawSourcePixelMatch'])
        state=json.loads((self.out/'worker-state.json').read_text()); self.assertEqual(state['localPID'],__import__('os').getpid())
    def test_actual_staged_guard_and_probe_share_the_control_bound_source(self):
        fake=FakeBoundary(output_fixture(self.root,self.request,self.digest))
        self.assertTrue(w.capabilities(w.Remote(fake))['available'])
        code,result=self.run_worker(fake);self.assertEqual(code,0,result)
        source=w.remote_script_bytes();staged=self.out/'reconstruct_v2_remote.ps1'
        self.assertEqual(staged.read_bytes(),source);self.assertEqual(fake.script_upload,source)
        self.assertEqual(json.loads((self.out/'control.json').read_text())['remoteSha256'],hashlib.sha256(source).hexdigest())
        for action,script in fake.scripts.items():
            with self.subTest(action=action): self.assertTrue(script.startswith(b'& {\n'+source+b'\n} -Action '))
        self.assertIn('probe',fake.scripts);self.assertIn('start',fake.scripts)
        spec=json.loads((self.out/'worker-state.json').read_text())['spec'];w.validate_spec(spec)
        self.assertEqual(spec['specHash'],w.sha(self.out/'control.json'))
        self.assertEqual(spec['taskArguments'],w.task_arguments(spec))
    def test_modified_guard_bytes_or_invocation_are_refused_before_upload_or_start(self):
        fake=FakeBoundary(output_fixture(self.root,self.request,self.digest));code,result=self.run_worker(fake)
        self.assertEqual(code,0,result)
        spec=json.loads((self.out/'worker-state.json').read_text())['spec'];boundary=FakeBoundary();remote=w.Remote(boundary)
        staged=self.out/'reconstruct_v2_remote.ps1';staged.write_bytes(staged.read_bytes()+b'\n# altered')
        with self.assertRaisesRegex(w.WorkerError,'hash mismatch'): remote.transfer(staged,staged.name,spec)
        with self.assertRaisesRegex(w.WorkerError,'ownership|hash mismatch'):
            remote.call('start',{**spec,'taskArguments':spec['taskArguments']+'; calc.exe'})
        core={k:v for k,v in spec.items() if k not in ('specHash','taskArguments')};core['remoteSha256']='0'*64
        old_spec={**core,'specHash':hashlib.sha256(w.canonical(core)).hexdigest()};old_spec['taskArguments']=w.task_arguments(old_spec)
        for action in ('initialize','unpack','start'):
            with self.subTest(action=action):
                with self.assertRaisesRegex(w.WorkerError,'hash-bound launch control'): remote.call(action,old_spec)
        self.assertEqual(boundary.calls,[])
        # A prior owned run remains inspectable for reconciliation after a guard update.
        self.assertTrue(remote.call('status',old_spec)['closed']);self.assertEqual(boundary.calls,['status'])
    def test_exit_zero_missing_artifacts_is_failure(self):
        outputs=output_fixture(self.root,self.request,self.digest); (outputs/'artifacts/train/scene.ply').unlink()
        code,r=self.run_worker(FakeBoundary(outputs)); self.assertEqual(code,2); self.assertNotEqual(r['status'],'success'); self.assertFalse((self.out/'artifacts').exists())
    def test_cancel_during_upload_still_reconciles(self):
        fake=FakeBoundary(cancel='upload'); code,r=self.run_worker(fake)
        self.assertEqual(code,130); self.assertFalse(fake.run_started); self.assertTrue(r['remoteCleanup']['confirmed']); self.assertIn('cancel',fake.calls)
    def test_cancel_during_collection_still_reconciles(self):
        fake=FakeBoundary(output_fixture(self.root,self.request,self.digest),cancel='download'); code,r=self.run_worker(fake)
        self.assertEqual(code,130); self.assertTrue(r['remoteCleanup']['confirmed']); self.assertEqual(fake.calls[-1],'cleanup')
    def test_download_progress_bytes_throttle_and_cancellation_first(self):
        self.out.mkdir(); worker=w.Worker(self.path,self.digest,self.out); worker.state['state']='collecting'
        archive=self.out/'outputs.tar.gz'; callback=worker.download_progress(archive,8*1024**2)
        tick=[100.0]
        with patch.object(w.time,'monotonic',side_effect=lambda:tick[0]),patch.object(w,'emit') as emitted:
            callback()
            self.assertEqual(emitted.call_args.kwargs['bytes'],0)
            with archive.open('wb') as stream: stream.truncate(4*1024**2)
            tick[0]=100.4; callback(); self.assertEqual(emitted.call_count,1)
            tick[0]=101.0; callback(); self.assertEqual(emitted.call_count,2)
            self.assertEqual(emitted.call_args.args,('collecting',))
            self.assertEqual(emitted.call_args.kwargs,{'bytes':4*1024**2,'totalBytes':8*1024**2,
                'progress':.5,'message':'Receiving output archive · 4.0 / 8.0 MiB'})
            self.assertEqual(json.loads((self.out/'worker-state.json').read_text())['collection'],
                             {'bytes':4*1024**2,'totalBytes':8*1024**2})
            with archive.open('wb') as stream: stream.truncate(8*1024**2)
            tick[0]=102.0; callback()
            self.assertEqual(emitted.call_args.args,('collecting',)); self.assertEqual(worker.state['state'],'collecting')
            tick[0]=102.1; worker.cancelled=True
            with self.assertRaises(w.Cancelled): callback()
            self.assertEqual(emitted.call_count,3)
    def test_archive_metadata_precedes_scp_and_corrupt_download_never_completes(self):
        class CorruptDownload(FakeBoundary):
            def run(self,argv,**kwargs):
                download=argv[0]=='scp' and argv[-2].startswith(w.TARGET+':')
                if download:
                    self.state_before_download=json.loads((Path(argv[-1]).parent/'worker-state.json').read_text())
                result=super().run(argv,**kwargs)
                if download:
                    p=Path(argv[-1]); body=bytearray(p.read_bytes()); body[-1]^=1; p.write_bytes(body)
                return result
        fake=CorruptDownload(output_fixture(self.root,self.request,self.digest)); events=io.StringIO()
        with contextlib.redirect_stdout(events):
            code=w.Worker(self.path,self.digest,self.out,remote=w.Remote(fake)).execute()
        state=fake.state_before_download
        self.assertEqual(state['outputArchive'],{'path':'outputs.tar.gz','bytes':fake.archive.stat().st_size,'sha256':w.sha(fake.archive)})
        self.assertEqual(state['collection'],{'bytes':0,'totalBytes':fake.archive.stat().st_size})
        messages=[json.loads(line) for line in events.getvalue().splitlines()]
        self.assertTrue(any(m.get('archiveSha256')==w.sha(fake.archive) for m in messages))
        self.assertEqual(code,2); self.assertNotIn('completed',[m['stage'] for m in messages])
        self.assertIn('SHA256/size mismatch',json.loads((self.out/'result.json').read_text())['error'])
        self.assertFalse((self.out/'artifacts').exists())
    def test_remote_failure_message_is_concise_with_durable_completion_evidence(self):
        out=output_fixture(self.root,self.request,self.digest)
        completion=json.loads((out/'completion.json').read_text())
        completion.update(exitCode=125,error='Suspended trainer identity mismatch',runId='evidence-run-id')
        w.save(out/'completion.json',completion)
        code,result=self.run_worker(FakeBoundary(out))
        self.assertEqual(code,2); self.assertEqual(result['error'],'Remote trainer failure: Suspended trainer identity mismatch')
        self.assertEqual(json.loads((self.out/'remote-completion.json').read_text()),completion)
        self.assertNotIn('evidence-run-id',result['error'])
    def test_remote_failure_without_error_reports_exit_code(self):
        out=output_fixture(self.root,self.request,self.digest)
        completion=json.loads((out/'completion.json').read_text()); completion['exitCode']=17
        w.save(out/'completion.json',completion)
        code,result=self.run_worker(FakeBoundary(out))
        self.assertEqual(code,2); self.assertEqual(result['error'],'Remote trainer failure: exitCode 17')
    def test_network_cleanup_unknown_blocks_success(self):
        fake=FakeBoundary(fail='cancel',cancel='upload'); code,r=self.run_worker(fake)
        self.assertEqual(code,2); self.assertEqual(r['state'],'interrupted'); self.assertFalse(r['remoteCleanup']['confirmed'])
    def test_pid_ownership_corruption_no_remote_command(self):
        fake=FakeBoundary(cancel='upload'); self.run_worker(fake)
        state=json.loads((self.out/'worker-state.json').read_text()); state['spec']['remote']='C:\\Splat'
        w.save(self.out/'worker-state.json',state); fake.calls=[]
        result=w.reconcile(self.out,w.Remote(fake)); self.assertFalse(result['confirmed']); self.assertEqual(fake.calls,[])
    def test_missing_owner_is_unknown(self):
        self.out.mkdir(); fake=FakeBoundary(); result=w.reconcile(self.out,w.Remote(fake))
        self.assertFalse(result['confirmed']); self.assertFalse(fake.calls)
    def test_unreadable_or_untyped_owner_is_unknown(self):
        self.out.mkdir(); fake=FakeBoundary()
        for contents in ('{broken','{}',json.dumps({'remoteAttempted':False})):
            with self.subTest(contents=contents):
                (self.out/'worker-state.json').write_text(contents)
                result=w.reconcile(self.out,w.Remote(fake)); self.assertFalse(result['confirmed']); self.assertFalse(fake.calls)
    def test_real_sigterm_during_upload_writes_cancelled_receipt(self):
        fake=FakeBoundary(cancel='signal-upload'); code,r=self.run_worker(fake)
        self.assertEqual(code,130); self.assertEqual(r['state'],'cancelled'); self.assertTrue(r['remoteCleanup']['confirmed'])
    def test_expired_deadline_never_launches(self):
        fake=FakeBoundary(); worker=w.Worker(self.path,self.digest,self.out,remote=w.Remote(fake)); worker.deadline=time.monotonic()-1
        with contextlib.redirect_stdout(io.StringIO()): code=worker.execute()
        r=json.loads((self.out/'result.json').read_text()); self.assertEqual(code,2); self.assertFalse(fake.calls)
        self.assertIn('deadline',r['error']); self.assertTrue(r['remoteCleanup']['confirmed'])
    def test_pid_reuse_at_remote_boundary_refuses_cleanup(self):
        class ReusedPid(FakeBoundary):
            def run(self,*args,**kwargs):
                response=super().run(*args,**kwargs)
                if self.calls[-1]=='cancel':
                    return json.dumps({'ok':False,'error':'Trainer PID/starttime/binary/commandline mismatch; refusing kill'})
                return response
        fake=ReusedPid(cancel='upload'); code,r=self.run_worker(fake)
        self.assertEqual(code,2); self.assertEqual(r['state'],'interrupted'); self.assertFalse(r['remoteCleanup']['confirmed'])
        self.assertNotIn('cleanup',fake.calls)
    def test_restart_reconciliation_updates_failure_receipt(self):
        fake=FakeBoundary(fail='cancel',cancel='upload'); self.run_worker(fake)
        fake.fail=None; fake.cancel=None
        result=w.reconcile(self.out,w.Remote(fake)); w.record_reconciliation(self.out,result)
        r=json.loads((self.out/'result.json').read_text())
        self.assertEqual(r['state'],'cancelled'); self.assertTrue(r['remoteCleanup']['confirmed'])
    def test_packaging_archive_rejects_changed_member(self):
        archive=self.root/'input.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for name,p in [('request.json',self.path),('optimization.json',self.path.parent/'optimization.json')]: tar.add(p,arcname=name,recursive=False)
            for f in self.request['dataset']['inventory']: tar.add(self.path.parent/'dataset'/f['path'],arcname='dataset/'+f['path'],recursive=False)
        w.verify_input_archive(archive,self.request,self.digest)
        self.request['dataset']['inventory'][0]['sha256']='0'*64
        with self.assertRaisesRegex(w.WorkerError,'archive content'): w.verify_input_archive(archive,self.request,self.digest)
    def test_local_subprocess_is_cancellable(self):
        started=time.monotonic()
        def check():
            if time.monotonic()-started>.15: raise w.Cancelled('stop')
        with self.assertRaises(w.Cancelled):
            w.CommandBoundary().run([sys.executable,'-c','import time; time.sleep(10)'],check=check,timeout=20)
        self.assertLess(time.monotonic()-started,2)
    def test_existing_ownership_never_relaunches(self):
        fake=FakeBoundary(cancel='upload'); self.run_worker(fake); fake.calls=[]
        with self.assertRaisesRegex(w.WorkerError,'Existing worker state'): self.run_worker(fake)
        self.assertFalse(fake.calls)
    def test_archive_traversal_ads_symlink_and_case_collision(self):
        cases=[('../escape',tarfile.REGTYPE),('/absolute',tarfile.REGTYPE),('artifacts/a:ads',tarfile.REGTYPE),('artifacts/link',tarfile.SYMTYPE),('artifacts/CON.txt',tarfile.REGTYPE)]
        for i,(name,kind) in enumerate(cases):
            with self.subTest(name=name):
                archive=self.root/f'bad{i}.tar.gz'
                with tarfile.open(archive,'w:gz') as tar:
                    item=tarfile.TarInfo(name); item.type=kind; item.linkname='/escape'; tar.addfile(item,io.BytesIO())
                with self.assertRaises(w.WorkerError): w.safe_extract(archive,self.root/f'unpacked{i}')
                self.assertFalse((self.root/f'unpacked{i}').exists())
        archive=self.root/'duplicate.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for name in ('artifacts/A','artifacts/a'): tar.addfile(tarfile.TarInfo(name),io.BytesIO())
        with self.assertRaises(w.WorkerError): w.safe_extract(archive,self.root/'duplicate')
    def test_full_ply_body_corruption_refused(self):
        out=output_fixture(self.root,self.request,self.digest); ply=out/'artifacts/train/scene.ply'
        data=bytearray(ply.read_bytes()); offset=data.index(b'end_header\n')+len(b'end_header\n'); struct.pack_into('<f',data,offset,float('nan')); ply.write_bytes(data)
        with self.assertRaisesRegex(w.WorkerError,'Nonfinite'): w.validate_outputs(out,self.request)
    def test_checkpoint_and_final_eval_corruption_refused(self):
        out=output_fixture(self.root,self.request,self.digest); p=out/'artifacts/train/checkpoints/checkpoint.resume'; raw=bytearray(p.read_bytes()); struct.pack_into('<i',raw,8,2); p.write_bytes(raw)
        with self.assertRaisesRegex(w.WorkerError,'iteration'): w.validate_outputs(out,self.request)
        struct.pack_into('<i',raw,8,3); p.write_bytes(raw); (out/'artifacts/train/metrics.csv').unlink()
        with self.assertRaisesRegex(w.WorkerError,'final scheduled'): w.validate_outputs(out,self.request)
    def test_png_body_crc_is_checked(self):
        p=self.root/'bad.png'; raw=bytearray(png()); raw[-1]^=1; p.write_bytes(raw)
        with self.assertRaisesRegex(w.WorkerError,'CRC'): w.validate_png(p)
    def test_read_only_capability_probe(self):
        fake=FakeBoundary(); value=w.capabilities(w.Remote(fake))
        self.assertTrue(value['available']); self.assertEqual(fake.calls,['probe']); self.assertFalse(fake.run_started)
    def test_capability_limits_match_ui_flat_contract_even_when_unavailable(self):
        for failure in (None,'probe'):
            with self.subTest(failure=failure):
                fake=FakeBoundary(fail=failure); value=w.capabilities(w.Remote(fake)); limits=value['limits']
                expected={'minIterations':1,'maxIterations':7000,'minGaussians':50000,'maxGaussians':1500000}
                for key,number in expected.items():
                    self.assertIs(type(limits[key]),int); self.assertEqual(limits[key],number)
                self.assertEqual(limits['iterations'],{'min':limits['minIterations'],'max':limits['maxIterations']})
                self.assertEqual(limits['gaussians'],{'min':limits['minGaussians'],'max':limits['maxGaussians']})
                self.assertEqual(fake.calls,['probe']); self.assertFalse(fake.run_started)
    @unittest.skipUnless(os.environ.get('RUN_RECONSTRUCT_V2_IDENTITY_PROBE')=='1',
                         'Explicit Windows probe opt-in; launches harmless cmd.exe only')
    def test_native_suspended_identity_reconnect_and_mismatch_refusals(self):
        source=(w.HERE/'reconstruct_v2_remote.ps1').read_text()
        functions=source.split("\ntry {\n    if ($Action -eq 'probe')",1)[0]
        self.assertLess(len(functions),len(source))
        native=base64.b64encode((w.HERE/'reconstruct_v2_job.cs').read_bytes()).decode()
        functions=base64.b64encode(functions.encode()).decode()
        harness=(w.HERE/'reconstruct_v2_identity_probe.ps1').read_text()
        script=f"& {{\n{harness}\n}} -NativeBase64 '{native}' -FunctionsBase64 '{functions}' -RunId '{uuid.uuid4().hex}'\n"
        bootstrap=base64.b64encode('$c=[Console]::In.ReadToEnd(); & ([scriptblock]::Create($c))'.encode('utf-16le')).decode()
        output=w.CommandBoundary().run(['ssh',*w.SSH_OPTIONS,w.TARGET,
            '"C:\\Program Files\\PowerShell\\7\\pwsh.exe" -NoProfile -NonInteractive -EncodedCommand '+bootstrap],
            input_bytes=script.encode(),timeout=40)
        report=json.loads(output)
        self.assertTrue(report['confirmed']); self.assertFalse(report['gpuTraining'])
        self.assertEqual(report['binary'],r'C:\Windows\System32\cmd.exe')
        self.assertEqual([c['mode'] for c in report['cases']],['cancel-suspended','resume-exit'])
        for case in report['cases']:
            self.assertTrue(case['closed']); self.assertTrue(all(case['rejections'].values()))
            self.assertEqual(case['persistedRecord']['creationTimeFileTime'],case['suspended']['native']['CreationTimeFileTime'])
            self.assertEqual(case['persistedRecord']['identityMethod'],'kernel-process-handle-v1')
        self.assertEqual(report['cases'][1]['exitCode'],0)


if __name__=='__main__': unittest.main()
