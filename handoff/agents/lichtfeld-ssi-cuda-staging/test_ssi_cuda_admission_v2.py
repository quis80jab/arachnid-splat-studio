"""Offline admission revision tests. Synthetic identity records only; no GPU/network."""
import copy
import json
from pathlib import Path
import sys
import unittest
sys.dont_write_bytecode=True
import ssi_cuda_admission_v2 as a
import cuda_ssi_depth_capture_v2 as c


def valid_report():
    rows=[];ids=[]
    for pid,path in zip((1272,1280),a.POLICY['allow_resolved_executables']):
        rows.append({'pid':pid,'reported_executable':path,'reported_used_memory':'[N/A]'})
        ids.append({'pid':pid,'process_image_path':path,'resolved_file_path':'\\\\?\\'+path,
          'creation_time_before':123456,'creation_time_after':123456,'active':True,'file_sha256':'a'*64,'file_bytes':4096})
    return {'gpu':{'name':'NVIDIA GeForce RTX 2080','utilization_percent':0,'used_mib':21,'total_mib':8192},
            'process_rows':rows,'identities':ids,'elapsed_seconds':.5}

class AdmissionTests(unittest.TestCase):
    def test_verified_exact_system32_ui_entries_permitted(self):
        self.assertEqual(a.decision(valid_report()),(True,[]))
        r=valid_report();r['process_rows']=[];r['identities']=[];self.assertEqual(a.decision(r),(True,[]))

    def test_name_alone_other_path_unknown_or_mismatch_refuses(self):
        for key,path in [('process_image_path','dwm.exe'),('process_image_path',r'C:\Temp\dwm.exe'),
                         ('resolved_file_path',r'C:\Windows\SysWOW64\dwm.exe'),
                         ('resolved_file_path',r'C:\Windows\System32\evil.exe')]:
            r=valid_report();r['identities'][0][key]=path;self.assertFalse(a.decision(r)[0])
        r=valid_report();r['process_rows'][0]['reported_executable']=r'C:\Temp\LogonUI.exe';self.assertFalse(a.decision(r)[0])
        r=valid_report();r['identities'][0]['process_image_path']=r'C:\Windows\System32\dwm.exe';self.assertFalse(a.decision(r)[0])

    def test_identity_failure_lifetime_hash_and_count_refuse(self):
        for field,value in [('error','Access denied'),('active',False),('creation_time_after',124),('file_sha256',''),('file_bytes',0),('pid',99)]:
            r=valid_report();r['identities'][0][field]=value;self.assertFalse(a.decision(r)[0],field)
        r=valid_report();r['identities'].pop();self.assertFalse(a.decision(r)[0])
        r=valid_report();r['process_rows'][1]['pid']=1272;self.assertFalse(a.decision(r)[0])
        r=valid_report();r['query_error']='Query failure';self.assertFalse(a.decision(r)[0])

    def test_gpu_capacity_and_time_limits_unchanged(self):
        for key,value in [('name','NVIDIA Other'),('utilization_percent',11),('used_mib',1025),('total_mib',22),('used_mib','N/A')]:
            r=valid_report();r['gpu'][key]=value;self.assertFalse(a.decision(r)[0],key)
        r=valid_report();r['elapsed_seconds']=12.01;self.assertFalse(a.decision(r)[0])
        r=valid_report();r['gpu'].update(utilization_percent=10,used_mib=1024,total_mib=1280)
        self.assertTrue(a.decision(r)[0])

    def test_original_source_numeric_inputs_worker_delivery_unchanged(self):
        self.assertEqual(c.assert_preserved(),57)
        old=c.original.verify_prepared(c.BASE)
        self.assertEqual(old['source'],c.original.prepare_source());self.assertEqual(old['numeric_policy'],c.original.POLICY)
        self.assertEqual(old['inputs'],c.original.fixture_inputs())
        worker,_=c.original.build_worker();self.assertEqual(worker,(c.BASE/'authored-worker.py').read_text())
        self.assertEqual(c.sha(c.canonical(old['numeric_policy'])),'2bdc804901f735b23d3f8174acd9ebb8d0adcb99ec90103ef0775bf888eb8af8')
        self.assertEqual(old['source']['sha256'],'6bac756fdd297095b9f187425afc2f88695918e8b3762de3bcd59dd71624fbe4')

    def test_admission_script_query_only_rights_and_compiles(self):
        source=Path(a.__file__).read_text();compile(source,'admission.py','exec')
        self.assertIn('open_process(0x1000,False,pid)',source)
        for name in ('QueryFullProcessImageNameW','GetFinalPathNameByHandleW','GetProcessTimes','GetExitCodeProcess','raw_stdout','raw_stderr'):
            self.assertIn(name,source)
        for forbidden in ('TerminateProcess','WriteProcessMemory','PROCESS_ALL_ACCESS','os.kill','taskkill'):
            self.assertNotIn(forbidden,source)

if __name__=='__main__':unittest.main()
