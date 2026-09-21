"""Read-only re-audit of ONE previously produced real native checkpoint.

Never invokes the native trainer, capabilities, inspection, a compiler or GPU.
Original failed summary/release/prepared bytes remain authoritative history.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import artifact_checks as a
import harness as h

ATTEMPT = h.ROOT/'runs/gpu-8f7e9a7503074d9fb113e31bd60fde35'
PREPARED = h.ROOT/'prepared/20260921T054313720706Z-73e1c75f'
REQUEST_SHA = 'e20d0af001906dec967673f95a1336cdc8a2b881e7c3485dc359c11502a53481'
CP_SHA = 'd8d98c9dea33d8c3b53fb5e69ac94b1c3ab9625187a5c8da4dc6ded7f00e82af'
HERE = Path(__file__).resolve().parent

def originals_unchanged():
    snapshot=a.strict_json(h.stable_file(HERE/'original-evidence-before.json')[1])
    actual={};total=0
    for root in (ATTEMPT, PREPARED):
        for p in sorted(root.rglob('*')):
            relative=str(p.relative_to(h.ROOT))
            if p.is_symlink(): actual[relative]={'symlink':str(p.readlink())}
            elif p.is_file():
                a.require(relative in snapshot and len(actual)<1024,'unexpected original evidence entry')
                size=p.stat().st_size
                a.require(size==snapshot[relative]['bytes'] and size<=a.MAX_ARTIFACT,'original evidence file extent')
                total+=size;a.require(total<=16*1024*1024,'original evidence aggregate bound')
                # Prepared hardlinks are deliberate refusal inputs; the sealed
                # inventory below separately validates their type/link counts.
                with p.open('rb') as stream:raw=stream.read(size+1)
                a.require(len(raw)==size,'original evidence size changed')
                actual[relative]={'bytes':len(raw),'sha256':a.sha(raw)}
    a.require(actual==snapshot,'original attempt/prepared evidence changed')
    return len(snapshot)

def audit():
    preserved=originals_unchanged();h.frozen_check()
    raw=h.stable_file(PREPARED/'request.json')[1]
    a.require(a.sha(raw)==REQUEST_SHA,'original request SHA')
    request=a.strict_json(raw)
    a.require(request['gpu']==h.gpu_cases() and request['limits']==h.LIMITS,'original workload/limits changed')
    a.require(h.tree_inventory(PREPARED/'inputs')==request['inventory'],'original prepared inventory changed')
    for name,digest in request['sourceSHA256'].items():
        a.require(a.sha(h.stable_file(PREPARED/'source'/name)[1])==digest,'original sealed source changed')
    binding=request['binary']
    proof=h.stable_file(Path(binding['path']),512*1024*1024,False)[0]
    a.require(proof=={k:binding[k] for k in proof},'current binary identity differs')
    case=request['gpu'][0];output=ATTEMPT/'output-none-float32'
    a.require(set(p.name for p in output.iterdir())=={'capabilities.json','report.json','state.lfapple','trained.ply'},'actual output tree')
    blobs={p.name:h.stable_file(p)[1] for p in output.iterdir()}
    a.require(a.sha(blobs['state.lfapple'])==CP_SHA,'actual checkpoint identity')
    records=[]
    for name in ('capabilities','runtime-files','none-float32'):
        record=a.strict_json(h.stable_file(ATTEMPT/(name+'.process.json'))[1]);record['case']=name;records.append(record)
        a.require(record['reason']=='exit' and record['returncode']==0 and record['leaderReaped'] and record['ownedGroupGone'],'saved native process result')
    result=records[-1];events=h.json_lines(result['stdout'])
    report=a.strict_json(blobs['report.json']);a.require(events[-1]==report,'stdout/file report identity')
    cp=a.checkpoint(blobs['state.lfapple'])
    outcome=a.audit_success(case,binding['buildIdentity'],h.proof(PREPARED/'inputs/gpu-none-float32/dataset.json')['sha256'],
        cp,a.ply(blobs['trained.ply']),report,a.strict_json(blobs['capabilities.json']),[e for e in events if e.get('stage')=='train'])
    stage={'none-float32':dict(checkpointFile=h.observe_checkpoint_file(output/'state.lfapple'),checkpointParsed=True,checkpointFullyAudited=True)}
    original=a.strict_json(h.stable_file(ATTEMPT/'summary.json')[1]);release=a.strict_json(h.stable_file(ATTEMPT/'RELEASE.json')[1])
    a.require(original['status']=='failed' and original['error']=='ValueError: mt19937_64 state shape','original failure scope')
    a.require(release['gpuSlotReleased'] and release['allOwnedGroupsGone'] and release['allOwnedLeadersReaped'],'saved release proof')
    a.require(originals_unchanged()==preserved,'original evidence changed during offline audit')
    return dict(schema='masked-cli-offline-reaudit-v2',status='passed',
        originalAttempt=str(ATTEMPT),originalRequestSHA256=REQUEST_SHA,originalSummaryUnchanged=True,
        originalCheckpointAuditsCompleted=0,retrospectiveCheckpointAuditsCompleted=1,
        priorNativeExecution=h.execution_evidence('gpu',records,stage),artifactAudit=outcome,
        rngProfile=a.RNG_PROFILE,rngSHA256=a.sha(cp['metadata']['random_state']['mt19937_64'].encode('ascii')),
        artifacts={name:{'bytes':len(data),'sha256':a.sha(data)} for name,data in sorted(blobs.items())},
        preservedOriginalFiles=preserved,originalRelease=release,
        nativeProcessesExecutedByThisAudit=0,gpuExecutedByThisAudit=False,
        fullMatrixQualified=False,remainingGPUCases=16,postGPUChecksExecuted=0,
        nativeDefectDemonstrated=False,fullParity=False,cudaCheckpointTransfer=False,maskedContinuationSupported=False)

if __name__=='__main__':
    result=audit()
    h.put(HERE/'offline-audit.json',h.encode(result))
    print(h.encode(result).decode(),end='')
