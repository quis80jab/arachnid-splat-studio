param([string]$Action, [string]$SpecBase64, [string]$NativeBase64, [string]$SpecPath, [string]$SpecSha256)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Binary = 'C:\Splat\LichtFeld-Studio\bin\LichtFeld-Studio.exe'
$BinarySha = '8825d3ae6149089b5bea307f74ec06848ee9572944046786f9a84dfee75e770e'
function Read-Json($p) { Get-Content -LiteralPath $p -Raw | ConvertFrom-Json }
function Write-Json($p, $v) {
    $tmp = $p + '.' + [guid]::NewGuid().ToString('N') + '.part'
    [IO.File]::WriteAllText($tmp, ($v | ConvertTo-Json -Depth 40 -Compress), (New-Object Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $tmp -Destination $p -Force
}
function Hash($p) { (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() }
function Plain-Path($p) {
    $part = [IO.Path]::GetFullPath($p)
    while ($part) {
        if (Test-Path -LiteralPath $part) {
            if ((Get-Item -Force -LiteralPath $part).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Reparse path refused' }
        }
        $part = [IO.Path]::GetDirectoryName($part)
    }
}
function Load-Native {
    if (-not ('ReconstructionJob' -as [type])) {
        if ($NativeBase64) { $code = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($NativeBase64)) }
        else {
            $p = $Spec.remote + '\reconstruct_v2_job.cs'
            if ((Hash $p) -cne $Spec.nativeSha256) { throw 'Native guardian hash mismatch' }
            $code = Get-Content -LiteralPath $p -Raw
        }
        Add-Type -TypeDefinition $code
    }
}
function Binary-Verified {
    Plain-Path $Binary
    if ((Hash $Binary) -cne $BinarySha) { throw 'Pinned executable SHA256 mismatch' }
}
# Shared with the Python capability check. Paths are literal and package versions require review.
$GpuIdlePolicyJson = @'
{
  "maxUsedMemoryMiB": 1024,
  "maxUtilizationPercent": 10,
  "maxPid": 4294967295,
  "processRowPattern": "[ \\t]*([1-9][0-9]*)[ \\t]*,[ \\t]*(?:\"([^\"\\x00-\\x1f]+)\"|([^\",\\x00-\\x1f]+?))[ \\t]*,[ \\t]*(\"?)(\\[N/A\\]|N/A|[0-9]+(?:\\.[0-9]+)?(?: MiB)?)\\4[ \\t]*",
  "desktopPaths": [
    "c:\\windows\\system32\\logonui.exe",
    "c:\\windows\\system32\\dwm.exe",
    "c:\\windows\\explorer.exe",
    "c:\\windows\\immersivecontrolpanel\\systemsettings.exe",
    "c:\\windows\\systemapps\\microsoft.windows.search_cw5n1h2txyewy\\searchapp.exe",
    "c:\\windows\\systemapps\\microsoftwindows.client.cbs_cw5n1h2txyewy\\textinputhost.exe",
    "c:\\windows\\systemapps\\microsoft.windows.startmenuexperiencehost_cw5n1h2txyewy\\startmenuexperiencehost.exe",
    "c:\\windows\\systemapps\\microsoft.lockapp_cw5n1h2txyewy\\lockapp.exe",
    "c:\\windows\\systemapps\\shellexperiencehost_cw5n1h2txyewy\\shellexperiencehost.exe",
    "c:\\program files\\windowsapps\\microsoft.microsoftofficehub_19.2609.37021.0_x64__8wekyb3d8bbwe\\m365copilot.exe",
    "c:\\program files\\windowsapps\\adobenotificationclient_6.0.0.1_x86__enpm4xejd91yc\\adobenotificationclient.exe",
    "c:\\program files\\windowsapps\\microsoft.549981c3f5f10_4.2308.1005.0_x64__8wekyb3d8bbwe\\cortana.exe",
    "c:\\program files\\epic games\\launcher\\portal\\binaries\\win64\\epicgameslauncher.exe",
    "c:\\program files\\epic games\\launcher\\portal\\extras\\overlay\\eosoverlayrenderer-win64-shipping.exe"
  ]
}
'@
$GpuIdlePolicy = $GpuIdlePolicyJson | ConvertFrom-Json
$policyBytes = [Text.Encoding]::UTF8.GetBytes($GpuIdlePolicyJson.Replace("`r`n","`n"))
$GpuIdlePolicySha256 = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($policyBytes)).ToLowerInvariant()
function Get-GpuAvailability($Gpu, $Apps) {
    $policy=$GpuIdlePolicy
    if ($null -eq $Gpu -or $Gpu.name -isnot [string] -or -not $Gpu.name.Trim()) { throw 'CUDA idle state is unverifiable: missing GPU identity' }
    foreach($key in @('memoryMiB','usedMemoryMiB','utilizationPercent')) {
        $n=$Gpu.$key
        if (-not ($n -is [long] -or $n -is [int] -or $n -is [double] -or $n -is [single] -or $n -is [decimal]) -or
            [double]::IsNaN([double]$n) -or [double]::IsInfinity([double]$n)) { throw ('CUDA idle state is unverifiable: invalid '+$key) }
    }
    if ($Gpu.memoryMiB -le 0 -or $Gpu.usedMemoryMiB -lt 0 -or $Gpu.usedMemoryMiB -gt $Gpu.memoryMiB -or
        $Gpu.utilizationPercent -lt 0 -or $Gpu.utilizationPercent -gt 100) { throw 'CUDA idle state is unverifiable: GPU telemetry out of range' }
    if ($Apps -isnot [array]) { throw 'CUDA idle state is unverifiable: missing process evidence' }
    $desktop=@(); $blocking=@(); $reasons=@()
    foreach($line in $Apps) {
        if ($line -isnot [string]) { throw 'CUDA idle state is unverifiable: invalid GPU process row' }
        if (-not $line.Trim()) { continue }
        $match=[regex]::Match($line,$policy.processRowPattern)
        if (-not $match.Success -or $match.Index -ne 0 -or $match.Length -ne $line.Length) { throw 'CUDA idle state is unverifiable: malformed GPU process row' }
        $processId=[long]$match.Groups[1].Value
        if ($processId -gt $policy.maxPid) { throw 'CUDA idle state is unverifiable: invalid GPU PID' }
        $processName=$(if($match.Groups[2].Success){$match.Groups[2].Value}else{$match.Groups[3].Value}).Trim()
        if (-not $processName) { throw 'CUDA idle state is unverifiable: missing GPU process name' }
        $entry=@{pid=$processId;name=$processName}
        if ($policy.desktopPaths -ccontains $processName.ToLowerInvariant()) { $desktop+=,$entry } else { $blocking+=,$entry }
    }
    if ($Gpu.usedMemoryMiB -gt $policy.maxUsedMemoryMiB) { $reasons+='GPU memory exceeds idle limit' }
    if ($Gpu.utilizationPercent -gt $policy.maxUtilizationPercent) { $reasons+='GPU utilization exceeds idle limit' }
    if ($blocking.Count) { $reasons+='Compute or unknown GPU processes present' }
    return @{idle=($reasons.Count -eq 0);desktopProcesses=$desktop;blockingProcesses=$blocking;idlePolicySha256=$GpuIdlePolicySha256}
}
function Probe {
    Binary-Verified
    Load-Native
    $version = (& $Binary --version 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Binary version probe failed' }
    $helpText = (& $Binary --help 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0) { throw 'Binary help probe failed' }
    foreach($flag in @('--headless','--undistort','--eval','--data-path','--output-path','--output-name','--iter','--strategy','--max-cap','--test-every','--resize_factor','--config')) {
        if (-not $helpText.Contains($flag)) { throw ('Missing CLI flag ' + $flag) }
    }
    $gpu = @(& nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $gpu.Count -ne 1) { throw 'Expected one accessible CUDA GPU' }
    $apps = @(& nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader)
    if ($LASTEXITCODE -ne 0) { throw 'GPU process query failed' }
    $row = @($gpu[0].Split(',') | ForEach-Object { $_.Trim() })
    if ($row.Count -ne 6) { throw 'CUDA idle state is unverifiable: malformed GPU telemetry' }
    foreach($i in @(3,4,5)) {
        if ($row[$i] -cnotmatch '^[0-9]+$') { throw 'CUDA idle state is unverifiable: nonnumeric GPU telemetry' }
    }
    $telemetry=@{name=$row[1];driver=$row[2];memoryMiB=[long]$row[3];usedMemoryMiB=[long]$row[4];utilizationPercent=[long]$row[5]}
    $decision=Get-GpuAvailability -Gpu $telemetry -Apps $apps
    foreach($name in @('tar.exe','schtasks.exe','Get-ScheduledTask','Register-ScheduledTask')) { $null = Get-Command $name }
    return @{executableSha256=$BinarySha;version=$version;idle=$decision.idle;gpu=$telemetry;apps=$apps;nativeGuardianCompiled=$true;idlePolicySha256=$decision.idlePolicySha256;desktopProcesses=$decision.desktopProcesses;blockingProcesses=$decision.blockingProcesses}
}
function Check-Spec {
    if ($Spec.runId -cnotmatch '^[a-f0-9]{32}$' -or $Spec.requestSha256 -cnotmatch '^[a-f0-9]{64}$') { throw 'Invalid ownership identity' }
    if ($Spec.remote -cne ('C:\Splat\splat-sites\reconstruct-v2-' + $Spec.runId) -or
        $Spec.task -cne ('Codex-ReconstructV2-' + $Spec.runId) -or
        $Spec.job -cne ('Global\Arachnid-ReconstructV2-' + $Spec.runId) -or
        $Spec.binary -cne $Binary -or $Spec.binarySha256 -cne $BinarySha) { throw 'Ownership allowlist mismatch' }
    Plain-Path $Spec.remote
}
function Ensure-Owner {
    if (-not (Test-Path -LiteralPath $Spec.remote)) { $null = New-Item -ItemType Directory -Path $Spec.remote }
    $path = $Spec.remote + '\owner.json'
    if (-not (Test-Path -LiteralPath $path)) {
        $others = @(Get-ChildItem -LiteralPath $Spec.remote -Force)
        if ($others.Count) { throw 'Unowned remote directory exists' }
        Write-Json $path @{specHash=$Spec.specHash;runId=$Spec.runId;requestSha256=$Spec.requestSha256;deadlineUtc=[DateTime]::UtcNow.AddSeconds(1200).ToString('o')}
    }
    $script:Owner = Read-Json $path
    if ($Owner.specHash -cne $Spec.specHash -or $Owner.runId -cne $Spec.runId -or $Owner.requestSha256 -cne $Spec.requestSha256) { throw 'Remote owner mismatch' }
}
function Check-Cancel {
    if (Test-Path -LiteralPath ($Spec.remote + '\cancel.flag')) { throw 'Cancellation requested' }
    if ([DateTime]::UtcNow -ge ([DateTime]$Owner.deadlineUtc).ToUniversalTime()) { throw 'Remote hard deadline reached' }
}
function Verify-Inputs {
    Check-Cancel
    Binary-Verified
    if ((Hash ($Spec.remote+'\request.json')) -cne $Spec.requestSha256) { throw 'Remote exact request hash mismatch' }
    $request = Read-Json ($Spec.remote+'\request.json')
    if ($request.schema -cne 'arachnid.reconstruction-request/v2' -or $request.profileId -cne 'lichtfeld-v0.5.3-windows-cuda' -or $request.dataset.root -cne 'dataset') { throw 'Remote request profile mismatch' }
    $seen = New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach($item in $request.dataset.inventory) {
        if ($item.path -cnotmatch '^(images/[A-Za-z0-9_.-]+\.(jpg|jpeg|png)|sparse/0/(cameras|images|points3D|rigs|frames)\.bin|meta/(frames|geo|evaluation-split)\.json)$' -or $item.path.Contains('..')) { throw 'Remote inventory path unsafe' }
        if (-not $seen.Add($item.path)) { throw 'Duplicate remote inventory path' }
        $p = $Spec.remote + '\dataset\' + $item.path.Replace('/','\')
        Plain-Path $p
        if ((Get-Item -LiteralPath $p).Length -ne $item.bytes -or (Hash $p) -cne $item.sha256) { throw ('Remote input hash mismatch: '+$item.path) }
        Check-Cancel
    }
    $all = @(Get-ChildItem -LiteralPath ($Spec.remote+'\dataset') -Recurse -Force)
    foreach($item in $all) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Remote input reparse point' }
        if (-not $item.PSIsContainer) {
            $rel = $item.FullName.Substring(($Spec.remote+'\dataset\').Length).Replace('\','/')
            if (-not $seen.Contains($rel)) { throw ('Unlisted remote input '+$rel) }
        }
    }
    if (@($all | Where-Object { -not $_.PSIsContainer }).Count -ne $seen.Count) { throw 'Remote inventory not complete' }
    foreach($pair in @(@('reconstruct_v2_remote.ps1',$Spec.remoteSha256),@('reconstruct_v2_job.cs',$Spec.nativeSha256),@('optimization.json',$request.trainer.optimizationConfigSha256))) {
        if ((Hash ($Spec.remote+'\'+$pair[0])) -cne $pair[1]) { throw ('Remote control hash mismatch: '+$pair[0]) }
    }
    Write-Json ($Spec.remote+'\input-verification.json') @{requestSha256=$Spec.requestSha256;files=$seen.Count;verified=$true;utc=[DateTime]::UtcNow.ToString('o')}
}
function Owned-Task {
    # A failed scheduler query is unknown, never evidence that the owned task is absent.
    $task = Get-ScheduledTask -TaskPath '\' -ErrorAction Stop | Where-Object { $_.TaskName -ceq $Spec.task }
    if ($task) {
        $actions = @($task.Actions)
        if ($actions.Count -ne 1 -or $actions[0].Execute -ine 'C:\Program Files\PowerShell\7\pwsh.exe' -or
            $actions[0].Arguments -cne $Spec.taskArguments -or $actions[0].WorkingDirectory -cne $Spec.remote -or
            $task.Description -cne $Spec.specHash -or $task.Settings.ExecutionTimeLimit -ne 'PT20M' -or
            -not $task.Settings.AllowHardTerminate -or @($task.Triggers | Where-Object { $null -ne $_ }).Count -ne 0) { throw 'Task ownership mismatch; no task mutation allowed' }
    }
    return $task
}
function New-TrainerRecord($guardian) {
    # CIM ExecutablePath can be null before startup. Kernel handle identity is authoritative.
    $native=$guardian.Identity
    if (-not $native.Running -or $native.Pid -ne $guardian.Pid -or $native.ImagePath -ine $Binary -or
        $guardian.RequestedCommandLine -cne $Spec.commandLine) { throw 'Suspended trainer native identity mismatch' }
    return @{identityMethod='kernel-process-handle-v1';runId=$Spec.runId;pid=$native.Pid;
        creationTimeFileTime=$native.CreationTimeFileTime;startTime=$native.StartTimeUtc;startTimeUtcTicks=$native.StartTimeUtcTicks;
        binary=$native.ImagePath;commandLine=$guardian.RequestedCommandLine;
        commandLineEvidence='Exact CreateProcess input bound to retained process handle before ResumeThread'}
}
function Check-TrainerRecord($record) {
    if ($record.identityMethod -cne 'kernel-process-handle-v1' -or $record.runId -cne $Spec.runId -or
        $record.commandLine -cne $Spec.commandLine -or $record.binary -ine $Binary -or
        ($record.pid -isnot [int] -and $record.pid -isnot [long]) -or $record.pid -le 0 -or $record.pid -gt [int]::MaxValue -or
        $record.creationTimeFileTime -isnot [string] -or $record.creationTimeFileTime -cnotmatch '^[1-9][0-9]+$') {
        throw 'Trainer ownership record mismatch'
    }
}
function Compare-TrainerIdentity($record,$native,$cim) {
    Check-TrainerRecord $record
    if ($null -eq $native) { return $null }
    if ($native.Pid -ne $record.pid -or $native.ImagePath -ine $record.binary -or
        $native.CreationTimeFileTime -cne $record.creationTimeFileTime -or
        $native.StartTimeUtcTicks -cne $record.startTimeUtcTicks) { throw 'Trainer kernel PID/starttime/image mismatch; refusing cleanup' }
    # These WMI fields can be unreadable while suspended. A readable mismatch still refuses.
    if ($cim -and ((-not [string]::IsNullOrWhiteSpace($cim.ExecutablePath) -and $cim.ExecutablePath -ine $record.binary) -or
        (-not [string]::IsNullOrWhiteSpace($cim.CommandLine) -and $cim.CommandLine -cne $record.commandLine))) {
        throw 'Trainer supplementary CIM image/commandline mismatch; refusing cleanup'
    }
    if ($native.Running) { return $native }
    return $null
}
function Trainer-Identity {
    $path = $Spec.remote+'\trainer-owner.json'
    if (-not (Test-Path -LiteralPath $path)) { return $null }
    $record = Read-Json $path
    Check-TrainerRecord $record
    # Query/synchronize rights only; missing, denied or reused PIDs never grant kill rights.
    $native=[ReconstructionJob]::ReadProcessIdentity([int]$record.pid)
    $cim=$null
    if ($native -and $native.Running) {
        try { $cim=Get-CimInstance Win32_Process -Filter ('ProcessId = '+[int]$record.pid) -ErrorAction Stop }
        catch { $cim=$null } # Optional supplement; the kernel query above must still succeed.
    }
    return Compare-TrainerIdentity $record $native $cim
}
function Status {
    Load-Native
    $task = Owned-Task
    $process = Trainer-Identity
    $active = [ReconstructionJob]::ActiveNamed($Spec.job)
    $running = $task -and ([string]$task.State -in @('Running','Queued'))
    $closed = (-not $running -and -not $process -and $active -eq 0)
    $completion = $null
    if (Test-Path -LiteralPath ($Spec.remote+'\completion.json')) { $completion=Read-Json ($Spec.remote+'\completion.json') }
    $log = ''
    $logPath=$Spec.remote+'\artifacts\train.log'
    if (Test-Path -LiteralPath $logPath) {
        $stream=New-Object IO.FileStream($logPath,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
        try {
            $null=$stream.Seek([Math]::Max(0,$stream.Length-131072),[IO.SeekOrigin]::Begin)
            $reader=New-Object IO.StreamReader($stream); $log=$reader.ReadToEnd()
        } finally { $stream.Dispose() }
    }
    return @{closed=$closed;activeProcesses=$active;taskState=$(if($task){[string]$task.State}else{'Absent'});completion=$completion;logTail=$log;deadlineUtc=$Owner.deadlineUtc}
}
function Guardian {
    $guardian=$null; $code=125; $failure=$null
    $targetLock=New-Object Threading.Mutex($false,'Global\Arachnid-ReconstructV2-CUDA-target')
    $targetLocked=$false
    try {
        try { $targetLocked=$targetLock.WaitOne(0) } catch [Threading.AbandonedMutexException] { $targetLocked=$true }
        if (-not $targetLocked) { throw 'Another owned CUDA worker is active' }
        Ensure-Owner; Verify-Inputs; Load-Native; Check-Cancel
        $probe=Probe
        if (-not $probe.idle) { throw 'CUDA target busy at launch' }
        $null=New-Item -ItemType Directory -Path ($Spec.remote+'\artifacts\train') -Force
        $acquired=$false
        try { $acquired=$mutex.WaitOne(10000) } catch [Threading.AbandonedMutexException] { $acquired=$true }
        if (-not $acquired) { throw 'Trainer launch mutex timeout' }
        try {
            Check-Cancel
            $guardian=[ReconstructionJob]::new($Spec.job,$Binary,$Spec.commandLine,$Spec.remote,($Spec.remote+'\artifacts\train.log'))
            Write-Json ($Spec.remote+'\trainer-owner.json') (New-TrainerRecord $guardian)
            Check-Cancel
            $null=Trainer-Identity
            $guardian.Resume()
        } finally { $mutex.ReleaseMutex() }
        while (-not $guardian.Exited) { Check-Cancel; Start-Sleep -Milliseconds 500 }
        $code=[int]$guardian.ExitCode
        # No surviving descendants are allowed, even if the trainer parent has exited.
        if ($guardian.Active -gt 0) { $guardian.Kill(125); $code=125; throw 'Trainer exited with live descendants' }
    } catch { $failure=$_.Exception.Message }
    finally {
        if ($guardian) {
            # This retained kernel handle owns the suspended-created PID and its complete job tree.
            if ($guardian.Active -gt 0) { $guardian.Kill(125) }
            for($i=0;$i -lt 100 -and $guardian.Active -gt 0;$i++) { Start-Sleep -Milliseconds 100 }
            $closed=($guardian.Active -eq 0); $guardian.Dispose()
        } else { $closed=$true }
        Write-Json ($Spec.remote+'\completion.json') @{runId=$Spec.runId;requestSha256=$Spec.requestSha256;exitCode=$code;error=$failure;treeClosed=$closed;utc=[DateTime]::UtcNow.ToString('o')}
        $null=New-Item -ItemType Directory -Path ($Spec.remote+'\artifacts') -Force
        [IO.File]::WriteAllText(($Spec.remote+'\artifacts\exitcode.txt'),([string]$code+"`n"))
        if ($targetLocked) { $targetLock.ReleaseMutex() }; $targetLock.Dispose()
    }
}

try {
    if ($Action -eq 'probe') { $answer=Probe }
    else {
        if ($SpecPath) {
            Plain-Path $SpecPath
            if ((Hash $SpecPath) -cne $SpecSha256) { throw 'Guardian control file hash mismatch' }
            $Spec=Read-Json $SpecPath
            $Spec | Add-Member -NotePropertyName specHash -NotePropertyValue $SpecSha256
            $argsText='-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File '+$Spec.remote+'\reconstruct_v2_remote.ps1 -Action guardian -SpecPath '+$Spec.remote+'\control.json -SpecSha256 '+$SpecSha256
            $Spec | Add-Member -NotePropertyName taskArguments -NotePropertyValue $argsText
        } else { $Spec=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($SpecBase64)) | ConvertFrom-Json }
        Check-Spec
        $mutex=New-Object Threading.Mutex($false,('Global\Arachnid-ReconstructV2-control-'+$Spec.runId))
        if ($Action -eq 'guardian') { Guardian; exit 0 }
        $locked=$false
        try {
            try { $locked=$mutex.WaitOne(30000) } catch [Threading.AbandonedMutexException] { $locked=$true }
            if (-not $locked) { throw 'Ownership control mutex timeout' }
            Ensure-Owner
            # Large upload verification/archiving must not hold the cancellation mutex.
            if ($Action -in @('unpack','archive','status','start')) { $mutex.ReleaseMutex(); $locked=$false }
            switch ($Action) {
                'initialize' { Check-Cancel; $answer=@{initialized=$true;deadlineUtc=$Owner.deadlineUtc} }
                'unpack' {
                    Check-Cancel
                    if ((Hash ($Spec.remote+'\input.tar.gz')) -cne $Spec.inputArchiveSha256) { throw 'Input archive SHA256 mismatch' }
                    if (Test-Path -LiteralPath ($Spec.remote+'\dataset')) { throw 'Input already unpacked' }
                    & tar.exe -xzf ($Spec.remote+'\input.tar.gz') -C $Spec.remote
                    if ($LASTEXITCODE -ne 0) { throw 'Input extraction failed' }
                    Verify-Inputs; $answer=@{verified=$true}
                }
                'start' {
                    Verify-Inputs
                    try { $locked=$mutex.WaitOne(10000) } catch [Threading.AbandonedMutexException] { $locked=$true }
                    if (-not $locked) { throw 'Task launch mutex timeout' }
                    Check-Cancel
                    if (Owned-Task) { throw 'Owned task already exists; reconcile instead of relaunching' }
                    $actionObj=New-ScheduledTaskAction -Execute 'C:\Program Files\PowerShell\7\pwsh.exe' -Argument $Spec.taskArguments -WorkingDirectory $Spec.remote
                    # S4U: run as this account whether or not anyone is logged on (an Interactive task never starts on an unattended box).
                    # Verified on scanstation2: S4U tasks start and see the RTX 2080 with no desktop session.
                    $principal=New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Limited
                    $settings=New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Seconds 1200) -MultipleInstances IgnoreNew -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
                    $null=Register-ScheduledTask -TaskName $Spec.task -TaskPath '\' -Action $actionObj -Principal $principal -Settings $settings -Description $Spec.specHash
                    $null=Owned-Task
                    Check-Cancel
                    Start-ScheduledTask -TaskName $Spec.task -TaskPath '\'
                    $answer=@{launched=$true}
                }
                'status' { $answer=Status }
                'cancel' {
                    [IO.File]::WriteAllText(($Spec.remote+'\cancel.flag'),$Spec.runId)
                    $task=Owned-Task
                    if ($task) { $null=Disable-ScheduledTask -TaskName $Spec.task -TaskPath '\' }
                    # Guardian observes flag and terminates only its retained job handle.
                    # Do not Stop-ScheduledTask until trainer/job closure is proven.
                    $answer=Status
                }
                'cleanup' {
                    $answer=Status
                    if (-not $answer.closed) { throw 'Remote closure unverified; task retained' }
                    $task=Owned-Task
                    if ($task) { Unregister-ScheduledTask -TaskName $Spec.task -TaskPath '\' -Confirm:$false }
                    $answer=Status
                }
                'archive' {
                    $answer=Status
                    if (-not $answer.closed -or -not $answer.completion -or $answer.completion.exitCode -ne 0 -or $answer.completion.error -or -not $answer.completion.treeClosed) { throw 'Cannot collect incomplete trainer' }
                    if (Test-Path -LiteralPath ($Spec.remote+'\cancel.flag')) { throw 'Collection cancelled' }
                    & tar.exe -czf ($Spec.remote+'\outputs.tar.gz') -C $Spec.remote artifacts completion.json trainer-owner.json input-verification.json
                    if ($LASTEXITCODE -ne 0) { throw 'Output archive failed' }
                    $answer=@{sha256=(Hash ($Spec.remote+'\outputs.tar.gz'));bytes=(Get-Item -LiteralPath ($Spec.remote+'\outputs.tar.gz')).Length}
                }
                default { throw 'Unsupported remote operation' }
            }
        } finally { if ($locked) { $mutex.ReleaseMutex() }; $mutex.Dispose() }
    }
    @{ok=$true;result=$answer} | ConvertTo-Json -Depth 40 -Compress
} catch {
    @{ok=$false;error=$_.Exception.Message} | ConvertTo-Json -Depth 8 -Compress
    exit 1
}
