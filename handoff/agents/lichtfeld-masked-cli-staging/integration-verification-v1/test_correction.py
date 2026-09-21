"""Offline RNG and execution-evidence regressions; no native trainer invocation."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import artifact_checks as a
import harness as h
from test_harness import reframe, synthetic_checkpoint, SCRATCH

SPEC=importlib.util.spec_from_file_location('audit_existing',h.ROOT/'offline-correction-v2/audit_existing.py')
existing=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(existing)
REAL_RNG=(existing.HERE/'genuine-rng.txt').read_text(encoding='ascii')

class RNGRegression(unittest.TestCase):
    def test_actual_native_libcxx_checkpoint_and_all_artifacts(self):
        result=existing.audit()
        self.assertEqual(result['status'],'passed')
        self.assertEqual(result['nativeProcessesExecutedByThisAudit'],0)
        self.assertEqual(result['priorNativeExecution']['nativeTrainingProcessesSucceeded'],1)
        self.assertEqual(result['retrospectiveCheckpointAuditsCompleted'],1)
        self.assertFalse(result['fullMatrixQualified'])
        self.assertEqual(a.sha(REAL_RNG.encode('ascii')),a.RNG_SEED1_TWO_DRAWS_SHA256)
    def test_actual_rng_has_no_serialized_cursor(self):
        self.assertEqual(len(REAL_RNG.split(' ')),312)
        self.assertGreater(int(REAL_RNG.split(' ')[-1]),312)
        raw=reframe(synthetic_checkpoint(),lambda m:m['random_state'].update(mt19937_64=REAL_RNG))
        self.assertEqual(a.checkpoint(raw)['rngProfile'],a.RNG_PROFILE)
        for text in (REAL_RNG+' 2',' '.join(REAL_RNG.split(' ')[:-1])):
            with self.assertRaisesRegex(ValueError,'state shape'):
                a.checkpoint(reframe(raw,lambda m:m['random_state'].update(mt19937_64=text)))
    def test_malformed_noncanonical_and_foreign_rng_refused(self):
        words=REAL_RNG.split(' ')
        bad=[REAL_RNG+' ', ' '+REAL_RNG, REAL_RNG.replace(' ','  ',1),REAL_RNG.replace(' ','\t',1),
             '0'+REAL_RNG,'+'.join(['',REAL_RNG]),'١'+REAL_RNG[1:],' '.join(['0']*312)]
        for word in ('18446744073709551616','-1','+1','00','x','1'*21):
            bad.append(' '.join([word,*words[1:]]))
        for text in bad:
            with self.subTest(text=text[:35]),self.assertRaises(ValueError):
                a.checkpoint(reframe(synthetic_checkpoint(),lambda m:m['random_state'].update(mt19937_64=text)))
    def test_shape_valid_wrong_rng_rejected_by_schedule_audit(self):
        raw=(existing.ATTEMPT/'output-none-float32/state.lfapple').read_bytes()
        raw=reframe(raw,lambda m:m['random_state'].update(mt19937_64=' '.join(str(i) for i in range(1,313))))
        cp=a.checkpoint(raw)
        # RNG schedule failure must occur before report/capability consequences;
        # capabilities here are genuine read-only bytes, all other fields unused.
        request=a.strict_json((existing.PREPARED/'request.json').read_bytes())
        caps=a.strict_json((existing.ATTEMPT/'output-none-float32/capabilities.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'exactly two native sampling draws'):
            a.audit_success(request['gpu'][0],request['binary']['buildIdentity'],'',cp,{}, {},caps,[])
    def test_saved_cpu_probe_proves_independent_seed_and_canonical_format(self):
        result=a.strict_json((existing.HERE/'probe-result.json').read_bytes())
        self.assertEqual(result['returncode'],0)
        output=a.strict_json(result['stdout'])
        self.assertEqual((output['libcppVersion'],output['stateWords']),(220108,312))
        self.assertTrue(output['exactSeedState'] and output['canonicalRoundtrip'])
        self.assertEqual((output['futureDrawsMatched'],output['corruptionRefusals']),(16,7))

class EvidenceRegression(unittest.TestCase):
    def test_process_success_does_not_require_artifact_audit(self):
        records=[dict(cpuOnly=False,case='one',reason='exit',returncode=0,stdout='{"stage":"train","iteration":1}\n')]
        training={'one':dict(checkpointFile={'status':'bytes-proven','proof':{}},checkpointParsed=False,checkpointFullyAudited=False)}
        e=h.execution_evidence('gpu',records,training)
        self.assertTrue(e['gpuExecuted']);self.assertEqual(e['nativeTrainingProcessesSucceeded'],1)
        self.assertEqual((e['checkpointFilesProduced'],e['checkpointsParsed'],e['checkpointsFullyAudited']),(1,0,0))
        training['one']['checkpointParsed']=True
        self.assertEqual(h.execution_evidence('gpu',records,training)['checkpointsFullyAudited'],0)
        training['one']['checkpointFullyAudited']=True
        self.assertEqual(h.execution_evidence('gpu',records,training)['checkpointsFullyAudited'],1)
    def test_exit_or_device_selection_alone_is_not_gpu_execution_proof(self):
        for record in (dict(cpuOnly=False,reason='exit',returncode=0,stdout='',stderr='Vulkan device: synthetic'),
                       dict(cpuOnly=False,reason='ownership-unresolved'),
                       dict(cpuOnly=False,reason='output-limit',stdout='not json\n{"stage":"train","iteration":true}')):
            e=h.execution_evidence('gpu',[record],{})
            self.assertIsNone(e['gpuExecuted']);self.assertTrue(e['gpuExecutionAttempted'])
        self.assertIs(h.execution_evidence('cpu',[dict(cpuOnly=True)],{})['gpuExecuted'],False)
    def test_partial_training_then_process_failure_remains_observed(self):
        e=h.execution_evidence('gpu',[dict(cpuOnly=False,reason='timeout',returncode=-15,stdout='{"stage":"train","iteration":1}\ntruncated')],{})
        self.assertTrue(e['gpuExecuted']);self.assertEqual(e['nativeTrainingProcessesSucceeded'],0)
    def test_file_proof_is_independent_of_parsing_and_refuses_links(self):
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            p=Path(temp)/'state.lfapple'
            self.assertEqual(h.observe_checkpoint_file(p)['status'],'absent')
            p.write_bytes(b'not a checkpoint; synthetic')
            self.assertEqual(h.observe_checkpoint_file(p)['status'],'bytes-proven')
            p.unlink();p.symlink_to('missing')
            self.assertEqual(h.observe_checkpoint_file(p)['status'],'unverified')
    def exercise_fake_boundary(self, fault):
        """Execute the orchestration, but replace its ONLY process boundary.

        Saved native artifacts are copied into a controlled synthetic run. Such
        tests are never reported as another genuine training/capture attempt.
        """
        old=a.strict_json((existing.PREPARED/'request.json').read_bytes())
        caps=a.strict_json((existing.ATTEMPT/'capabilities.process.json').read_bytes())
        runtime=a.strict_json((existing.ATTEMPT/'runtime-files.process.json').read_bytes())
        process=a.strict_json((existing.ATTEMPT/'none-float32.process.json').read_bytes())
        blobs={p.name:p.read_bytes() for p in (existing.ATTEMPT/'output-none-float32').iterdir()}
        with tempfile.TemporaryDirectory(dir=SCRATCH) as temp:
            root=Path(temp);binary=root/'NOT-AN-EXECUTABLE';binary.write_bytes(b'synthetic fake process boundary only')
            binding={**h.proof(binary),'buildIdentity':old['binary']['buildIdentity']}
            req={**old,'binary':binding,'runtime':{'proofs':[]},'gpu':old['gpu'][:2]}
            calls=[]
            def fake(argv,env,timeout,cwd):
                calls.append(argv)
                if argv[1]=='--capabilities':return copy.deepcopy(caps)
                if argv[1]=='--runtime-files-json':return copy.deepcopy(runtime)
                if len(calls)>3:
                    return dict(reason='exit',returncode=2,leaderReaped=True,ownedGroupGone=True,outputUTF8Valid=True,stdout='',stderr='synthetic intentional second-case stop')
                output=Path(argv[argv.index('--output')+1]);output.mkdir()
                data=dict(blobs);response=copy.deepcopy(process)
                if fault=='parser':data['state.lfapple']=data['state.lfapple'][:-1]
                elif fault=='full-audit':
                    report=a.strict_json(data['report.json']);report['fullParity']=True;data['report.json']=h.encode(report)
                    events=h.json_lines(response['stdout']);events[-1]=report;response['stdout']=''.join(h.encode(e).decode() for e in events)
                for name,raw in data.items():(output/name).write_bytes(raw)
                if fault=='unknown-ownership':raise RuntimeError('injected cleanup evidence unavailable')
                if fault=='utf8':response['outputUTF8Valid']=False
                return response
            with patch.object(h,'ROOT',root),patch.object(h,'verify_prepared',return_value=req),\
                 patch.object(h,'child',side_effect=fake),patch.object(h,'runtime_proof',return_value={'proofs':[]}),patch.object(h,'frozen_check'):
                with self.assertRaises(RuntimeError):h.execute(existing.PREPARED,'synthetic-test-not-a-grant','gpu',True)
            runs=list((root/'runs').iterdir());self.assertEqual(len(runs),1)
            summary=a.strict_json((runs[0]/'summary.json').read_bytes());release=a.strict_json((runs[0]/'RELEASE.json').read_bytes())
            self.assertEqual(len(calls),4 if fault=='success-then-stop' else 3)
            return summary,release
    def test_actual_orchestration_records_production_before_parser_failure(self):
        s,r=self.exercise_fake_boundary('parser')
        self.assertIn('checkpoint section extents',s['error']);self.assertTrue(s['gpuExecuted'])
        self.assertEqual((s['nativeTrainingProcessesSucceeded'],s['checkpointFilesProduced'],s['checkpointsParsed'],s['checkpointsFullyAudited']),(1,1,0,0))
        self.assertTrue(r['gpuSlotReleased'])
    def test_actual_orchestration_distinguishes_parse_and_audit_failure(self):
        s,r=self.exercise_fake_boundary('full-audit')
        self.assertIn('report state/identity',s['error'])
        self.assertEqual((s['checkpointFilesProduced'],s['checkpointsParsed'],s['checkpointsFullyAudited']),(1,1,0))
        self.assertTrue(r['gpuSlotReleased'])
    def test_actual_orchestration_audited_case_survives_later_failure(self):
        s,r=self.exercise_fake_boundary('success-then-stop')
        self.assertEqual(s['nativeTrainingProcessAttempts'],2)
        self.assertEqual((s['nativeTrainingProcessesSucceeded'],s['checkpointFilesProduced'],s['checkpointsParsed'],s['checkpointsFullyAudited']),(1,1,1,1))
        self.assertTrue(r['gpuSlotReleased'])
    def test_bad_utf8_does_not_hide_exit_or_file_production(self):
        s,r=self.exercise_fake_boundary('utf8')
        self.assertIn('not UTF-8',s['error'])
        self.assertEqual((s['nativeTrainingProcessesSucceeded'],s['checkpointFilesProduced'],s['checkpointsParsed']),(1,1,0))
        self.assertTrue(r['gpuSlotReleased'])
    def test_unknown_child_ownership_never_releases_slot(self):
        s,r=self.exercise_fake_boundary('unknown-ownership')
        self.assertEqual((s['nativeTrainingProcessesSucceeded'],s['checkpointFilesProduced'],s['checkpointsParsed']),(0,1,0))
        self.assertIsNone(s['gpuExecuted']);self.assertTrue(s['gpuExecutionAttempted'])
        self.assertFalse(r['gpuSlotReleased']);self.assertFalse(r['allOwnedLeadersReaped'])

if __name__=='__main__':unittest.main(verbosity=2)
