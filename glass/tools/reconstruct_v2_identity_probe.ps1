# Explicit diagnostic only. It can create only harmless cmd.exe /d /c exit 0 probes.
# Production worker actions do not expose or call this diagnostic.
param([string]$NativeBase64,[string]$FunctionsBase64,[string]$RunId)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
if($RunId -cnotmatch '^[a-f0-9]{32}$'){throw 'Invalid diagnostic run identity'}
. ([scriptblock]::Create([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($FunctionsBase64)))) -NativeBase64 $NativeBase64
Load-Native
$root='C:\Splat\splat-sites\reconstruct-v2-identityprobe-'+$RunId
Plain-Path $root
if(Test-Path -LiteralPath $root){throw 'Diagnostic root already exists'}
$null=New-Item -ItemType Directory -Path $root
$Binary='C:\Windows\System32\cmd.exe'
$command='C:\Windows\System32\cmd.exe /d /c exit 0'
$Spec=@{remote=$root;runId=$RunId;commandLine=$command}
$report=@{schema='arachnid.reconstruction-native-identity-probe/v1';runId=$RunId;binary=$Binary;gpuTraining=$false;cases=@()}
function Require($condition,$message){if(-not $condition){throw $message}}
function Rejects($block){try{& $block|Out-Null;return $false}catch{return $true}}
function Clone($value){return ($value|ConvertTo-Json -Depth 20 -Compress|ConvertFrom-Json)}
$safeToRemove=$true
try {
foreach($mode in @('cancel-suspended','resume-exit')){
    $jobName='Global\Arachnid-ReconstructV2-identityprobe-'+$RunId+'-'+$mode
    $guard=$null;$closed=$false
    $case=@{mode=$mode}
    try{
        $safeToRemove=$false
        $guard=[ReconstructionJob]::new($jobName,$Binary,$command,$root,($root+'\'+$mode+'.log'))
        $native=$guard.Identity
        $cim=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$guard.Pid)
        $case.suspended=@{native=$native;cimImage=$cim.ExecutablePath;cimCommandLine=$cim.CommandLine}
        Require ($native.Running -and $native.ImagePath -ieq $Binary) 'Native suspended image mismatch'
        Require ($guard.Active -eq 1 -and [ReconstructionJob]::ActiveNamed($jobName) -eq 1) 'Suspended process not in owned job'
        $record=New-TrainerRecord $guard
        Write-Json ($root+'\trainer-owner.json') $record
        $record=Read-Json ($root+'\trainer-owner.json')
        $reopened=[ReconstructionJob]::ReadProcessIdentity($guard.Pid)
        Require ($reopened.CreationTimeFileTime -ceq $native.CreationTimeFileTime) 'Reopened handle creation ticks differ'
        Require ($null -ne (Trainer-Identity)) 'Production reconnect failed while suspended'
        Require ($null -ne (Compare-TrainerIdentity $record $reopened $null)) 'Missing optional CIM was rejected'
        Require ($null -ne (Compare-TrainerIdentity $record $reopened ([pscustomobject]@{ExecutablePath=$null;CommandLine=$null}))) 'Empty optional CIM was rejected'
        $wrongTime=Clone $reopened;$wrongTime.CreationTimeFileTime=([long]$record.creationTimeFileTime+1).ToString()
        $wrongPid=Clone $reopened;$wrongPid.Pid+=1
        $wrongImage=Clone $reopened;$wrongImage.ImagePath='C:\Windows\System32\different.exe'
        $wrongRecord=Clone $record;$wrongRecord.commandLine+=' & echo wrong'
        $case.rejections=@{
            oneTickDifference=(Rejects {Compare-TrainerIdentity $record $wrongTime $null})
            reusedPid=(Rejects {Compare-TrainerIdentity $record $wrongPid $null})
            nativeImage=(Rejects {Compare-TrainerIdentity $record $wrongImage $null})
            requestedCommand=(Rejects {Compare-TrainerIdentity $wrongRecord $reopened $null})
            readableCimCommand=(Rejects {Compare-TrainerIdentity $record $reopened ([pscustomobject]@{ExecutablePath=$null;CommandLine='different'})})
            readableCimImage=(Rejects {Compare-TrainerIdentity $record $reopened ([pscustomobject]@{ExecutablePath='C:\wrong.exe';CommandLine=$command})})
        }
        foreach($key in $case.rejections.Keys){Require $case.rejections[$key] ('Identity mismatch accepted: '+$key)}
        $case.persistedRecord=$record
        if($mode -eq 'resume-exit'){
            $guard.Resume()
            for($i=0;$i -lt 100 -and -not $guard.Exited;$i++){Start-Sleep -Milliseconds 50}
            Require $guard.Exited 'Harmless cmd did not exit'
            Require ($guard.ExitCode -eq 0) 'Harmless cmd exit code was not zero'
            $case.exitCode=$guard.ExitCode
        } else {$guard.Kill(125);$case.exitCode=125}
        for($i=0;$i -lt 100 -and $guard.Active -gt 0;$i++){Start-Sleep -Milliseconds 50}
        Require ($guard.Active -eq 0) 'Owned harmless job has remaining processes'
        # Keep the creation handle open: Windows may retain an exited process object whose
        # image query no longer works. Reconnect must prove closure using its kernel signal.
        for($i=0;$i -lt 5;$i++){
            Require ($null -eq ([ReconstructionJob]::ReadProcessIdentity($guard.Pid))) 'Exited-but-open kernel object was not recognized as closed'
        }
        $case.exitedObjectReconnectVerified=$true
    } finally {
        if($guard){
            if($guard.Active -gt 0){$guard.Kill(125)}
            for($i=0;$i -lt 100 -and $guard.Active -gt 0;$i++){Start-Sleep -Milliseconds 50}
            $closed=($guard.Active -eq 0);$guard.Dispose()
        }
        $case.closed=$closed
        $safeToRemove=$closed
    }
    Require $closed 'Harmless probe cleanup not confirmed'
    Require ($null -eq (Trainer-Identity)) 'Exited harmless process reported still active'
    Require ([ReconstructionJob]::ActiveNamed($jobName) -eq 0) 'Owned job not empty after disposal'
    $report.cases+=,$case
}
$report.confirmed=$true
$report|ConvertTo-Json -Depth 30 -Compress
} finally {
    # Only this freshly created directory, after its complete process tree is closed.
    if($safeToRemove){Remove-Item -LiteralPath $root -Recurse -Force}
}
