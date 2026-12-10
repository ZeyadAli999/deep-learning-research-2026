param(
    [Parameter(Mandatory)][string]$Work,
    [decimal]$BaselineHours = 1.22,
    [int]$StewardReserveMinutes = 18,
    [ValidateSet('Inference','VerifySeals','Score')][string]$Stage = 'Inference'
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path $PSScriptRoot -Parent
$cli = Join-Path (Split-Path $Work -Parent) 'kaggle-cli\Scripts\kaggle.exe'
$env:PYTHONPATH = Join-Path $repository 'src'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'
$owner = 'zeyadsaid777'
$lock = Get-Content -LiteralPath (Join-Path $Work 'pixels/task15-lock.json') -Raw | ConvertFrom-Json
$conditions = @($lock.images.PSObject.Properties.Name)
$collaborationPath = Join-Path $Work 'collaboration.json'
$collaboration = $null
$peerReserve = 0
if (Test-Path -LiteralPath $collaborationPath) {
    $collaboration = Get-Content -LiteralPath $collaborationPath -Raw | ConvertFrom-Json
    $lockHash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $Work 'pixels/task15-lock.json')).Hash.ToLowerInvariant()
    if ($collaboration.lock_sha256 -cne $lockHash -or $collaboration.primary -cne $owner -or
        $collaboration.peer -notmatch '^[a-z0-9][a-z0-9_-]{1,49}$' -or $collaboration.peer -eq $owner -or
        $collaboration.peer_reserve_minutes -ne 34 -or
        (Compare-Object $collaboration.checkpoints @('mobilenetv2-05-17','mobilenetv2-05-41','mobilenetv2-05-83'))) {
        throw 'Invalid private collaboration assignment'
    }
    $peerReserve = [decimal]$collaboration.peer_reserve_minutes
}
$log = Join-Path $Work 'inference-status.log'
$launchDir = Join-Path $Work 'launch-records'
New-Item -ItemType Directory -Path $launchDir -Force | Out-Null

function Status-Record([string]$message) {
    "$(Get-Date -Format o) $message" | Tee-Object -FilePath $log -Append
}

function Restore-KaggleOAuth {
    $python = Join-Path (Split-Path $cli -Parent) 'python.exe'
    $script = @'
import sys
from kaggle import api
from kagglesdk import KaggleCredentials

owner = sys.argv[1]
try:
    with api.build_kaggle_client() as client:
        credentials = KaggleCredentials.load(client=client)
        if credentials is None or credentials.get_username() != owner:
            raise ValueError('The expected cached Kaggle account is unavailable')
        credentials.refresh_access_token()
        if credentials.introspect() != owner:
            raise ValueError('Refreshed account differs from the registered Kaggle owner')
except Exception as error:
    raise SystemExit(f'Cached Kaggle OAuth refresh failed ({type(error).__name__})') from None
'@
    & $python -c $script $owner 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Check-Budget([int]$seconds, [int]$reserve = $StewardReserveMinutes) {
    $quota = & $cli quota
    if ($LASTEXITCODE -ne 0) { throw 'Kaggle quota unavailable' }
    $row = ($quota | Select-String '^GPU\s+([0-9.]+)h\s+([0-9.]+)h' | Select-Object -First 1).Matches
    if (!$row) { throw 'Could not parse account GPU meter' }
    $used = ([decimal]$row.Groups[1].Value - $BaselineHours) * 60
    $available = [decimal]$row.Groups[2].Value * 60
    $planned = $seconds / 60 + $reserve
    if ($used -lt 0 -or $used + $peerReserve + $planned + [decimal]0.6 -gt 90 -or $planned + [decimal]0.6 -gt $available) {
        throw "GPU cap would be exceeded. Used $used minutes, next segment and steward reserve $planned minutes."
    }
    [ordered]@{stage=$Stage; checked_at=(Get-Date -Format o); reported_used_hours=[decimal]$row.Groups[1].Value;
               reported_remaining_hours=[decimal]$row.Groups[2].Value; task_minutes=$used; reserved_minutes=$planned;
               peer_reserve_minutes=$peerReserve} |
        ConvertTo-Json -Compress | Add-Content -LiteralPath (Join-Path $Work 'gpu-meter.jsonl') -Encoding utf8
    Status-Record "Meter used $used Task 15 minutes and $available account minutes available"
}

function Wait-ForCompletion([string]$reference) {
    $prior = ''
    $failures = 0
    $refreshed = $false
    while ($true) {
        $result = & $cli kernels status $reference 2>&1
        if ($LASTEXITCODE -ne 0) {
            $failures++
            if (!$refreshed -and ($result -join ' ') -match "kernels.get.*denied|Authentication required") {
                $quota = & $cli quota 2>&1
                if ($LASTEXITCODE -ne 0 -and ($quota -join ' ') -match 'Authentication required') {
                    $refreshed = $true
                    if (Restore-KaggleOAuth) {
                        Status-Record 'Refreshed the expired owner OAuth token while following the existing version'
                        continue
                    }
                }
            }
            if ($failures -ge 3) { throw "Status endpoint failed three times for $reference" }
            Start-Sleep -Seconds 40
            continue
        }
        $failures = 0
        $refreshed = $false
        if ($result -ne $prior) {
            Status-Record $result
            $prior = $result
        }
        if ($result -match 'KernelWorkerStatus.COMPLETE') { return }
        if ($result -notmatch 'KernelWorkerStatus.(QUEUED|RUNNING)') {
            throw "Kaggle reports a terminal non-success state for $reference"
        }
        Start-Sleep -Seconds 48
    }
}

function Confirm-VersionAbsent([string]$slug, [int]$version) {
    $response = & $cli kernels status "$owner/$slug/$version" 2>&1
    if ($LASTEXITCODE -eq 0) { return $false }
    $detail = $response -join ' '
    if ($detail -match '404 Client Error|resource was not found') { return $true }
    if ($detail -match "Permission 'kernels.get' was denied") {
        $owned = & $cli kernels list --mine -s $slug --format json --page-size 30
        if ($LASTEXITCODE -eq 0 -and (($owned -join '') -eq 'Not found')) { return $true }
    }
    throw "Kaggle did not establish the absence of $owner/$slug/$version"
}

function Confirm-Notebook([string]$slug, [string]$path, [int]$cap) {
    $preview = Join-Path $Work "remote-$slug"
    $remoteMetadata = Join-Path $preview 'kernel-metadata.json'
    & $cli kernels pull "$owner/$slug/1" -p $preview -m 2>$null
    if ($LASTEXITCODE -ne 0) {
        if (!(Confirm-VersionAbsent $slug 1)) { throw "Cannot inspect existing private notebook $slug" }
        & $cli kernels push -p $path --no-run --accelerator NvidiaTeslaT4 --timeout $cap
        if ($LASTEXITCODE -ne 0) { throw "Could not save inactive version for $slug" }
        & $cli kernels pull "$owner/$slug/1" -p $preview -m
        if ($LASTEXITCODE -ne 0) { throw "Could not verify remote notebook for $slug" }
    }
    $remote = Get-Content -LiteralPath $remoteMetadata -Raw | ConvertFrom-Json
    $local = Get-Content -LiteralPath (Join-Path $path 'kernel-metadata.json') -Raw | ConvertFrom-Json
    $localCell = (Get-Content -LiteralPath (Join-Path $path 'run.ipynb') -Raw | ConvertFrom-Json).cells[0].source -join ''
    $remoteCell = (Get-Content -LiteralPath (Join-Path $preview $remote.code_file) -Raw | ConvertFrom-Json).cells[0].source -join ''
    if (!$remote.is_private -or $remote.enable_internet -or $remote.machine_shape -ne 'NvidiaTeslaT4' -or
        $remote.kernel_sources.Count -or $remote.model_sources.Count -or $remote.competition_sources.Count -or
        ($remoteCell -cne $localCell) -or
        (Compare-Object ($remote.dataset_sources | Sort-Object) ($local.dataset_sources -replace '/1$','' | Sort-Object))) {
        throw "Remote privacy, source or mounts differ for $slug"
    }
    Wait-ForCompletion "$owner/$slug/1"
}

function Save-Launch([string]$path, $launch) {
    $stream = [IO.File]::Open($path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        $bytes = [Text.Encoding]::UTF8.GetBytes(($launch | ConvertTo-Json -Compress))
        $stream.Write($bytes, 0, $bytes.Length)
    } finally { $stream.Dispose() }
}

function Start-Steward([bool]$score) {
    $slug = if ($score) { 'aie332-t15-locked-steward' } else { 'aie332-t15-seal-verifier' }
    $cap = if ($score) { 660 } else { 420 }
    $reserve = if ($score) { 0 } else { 11 }
    $pattern = if ($score) { '^(task15-score-receipt\.json|inference-summary\.json|descriptive-summary\.json|chunk-counts\.jsonl)$' } else { '^task15-verified-matrix\.json$' }
    $reference = "$owner/$slug/2"
    $launchPath = Join-Path $launchDir "$slug.json"
    $path = Join-Path $Work $slug
    if (!(Test-Path -LiteralPath $launchPath)) {
        if (!(Confirm-VersionAbsent $slug 2)) {
            throw "Cannot establish that new version is absent for $slug"
        }
        Confirm-Notebook $slug $path $cap
        Check-Budget $cap $reserve
        Save-Launch $launchPath ([ordered]@{slug=$slug; reference=$reference; timeout_seconds=$cap; submitted_at=(Get-Date -Format o)})
        & $cli kernels push -p $path --accelerator NvidiaTeslaT4 --timeout $cap
        if ($LASTEXITCODE -ne 0) { throw "Submission outcome is uncertain for $reference" }
    }
    Wait-ForCompletion $reference
    & $cli kernels output $reference -p (Join-Path $Work "out-$slug") --file-pattern $pattern --quiet
    if ($LASTEXITCODE -ne 0) { throw "Could not retrieve $reference" }
    Check-Budget 0 0
}

function Invoke-Segment([string]$architecture, [int]$seed, [string[]]$selected, [int]$retry) {
    $suffix = if ($retry) { "-r$retry" } else { '' }
    $slug = "aie332-t15-$architecture-$seed$suffix"
    $path = Join-Path $Work $slug
    $launchPath = Join-Path $launchDir "$slug.json"
    $receiptPath = Join-Path $Work "segment-receipts/$slug.json"
    $reference = "$owner/$slug/2"
    $cap = 660
    if ($retry) {
        $cap = [Math]::Min(720, [Math]::Max(180, 120 + 10 * $selected.Count))
    }
    if (!(Test-Path -LiteralPath $launchPath)) {
        if (!(Confirm-VersionAbsent $slug 2)) {
            throw "Cannot establish that new version is absent for $slug"
        }
        if ($retry) {
            & python (Join-Path $repository 'scripts/stage_v2_evaluation.py') jobs --work $Work --owner $owner --architecture $architecture --seed $seed --conditions @selected --retry $retry --cap $cap
            if ($LASTEXITCODE -ne 0) { throw 'Could not stage remaining conditions' }
        }
        Confirm-Notebook $slug $path $cap
        Check-Budget $cap
        $launch = [ordered]@{slug=$slug; reference=$reference; architecture=$architecture; seed=$seed;
                            conditions=$selected; timeout_seconds=$cap; submitted_at=(Get-Date -Format o)}
        Save-Launch $launchPath $launch
        & $cli kernels push -p $path --accelerator NvidiaTeslaT4 --timeout $cap
        if ($LASTEXITCODE -ne 0) { throw "Submission outcome is uncertain for $reference" }
    } else {
        $stored = Get-Content -LiteralPath $launchPath -Raw | ConvertFrom-Json
        if ($stored.reference -eq "$owner/$slug/3" -and $stored.supersedes -eq $reference) {
            $prior = & $cli kernels status $reference
            if ($LASTEXITCODE -ne 0 -or "$prior" -notmatch 'KernelWorkerStatus.CANCEL_ACKNOWLEDGED') {
                throw "Replacement cannot supersede an active or unknown session $reference"
            }
            $reference = $stored.reference
        }
        if ($stored.reference -ne $reference -or (Compare-Object $stored.conditions $selected)) {
            throw "Recorded submission differs from current selection for $slug"
        }
    }
    Wait-ForCompletion $reference
    if (!(Test-Path -LiteralPath $receiptPath)) {
        $out = Join-Path $Work "out-$slug"
        & $cli kernels output $reference -p $out --page-size 200 --file-pattern '^segment.zip$' --quiet
        if ($LASTEXITCODE -ne 0) { throw "Could not retrieve $reference" }
        & python (Join-Path $repository 'scripts/collect_v2_segment.py') --work $Work --launch $launchPath --bundle (Join-Path $out 'segment.zip')
        if ($LASTEXITCODE -ne 0) { throw "Seal verification failed for $reference" }
    }
    $record = Get-Content -LiteralPath $receiptPath -Raw | ConvertFrom-Json
    $record | Write-Output
}

Push-Location -LiteralPath $repository
try {
    if ($Stage -ne 'Inference') {
        Start-Steward ($Stage -eq 'Score')
        return
    }
    foreach ($architecture in 'resnet20', 'mobilenetv2-05') {
        if ($collaboration -and $architecture -eq 'mobilenetv2-05') { continue }
        foreach ($seed in 17, 41, 83) {
            $result = @(Invoke-Segment $architecture $seed $conditions 0)[-1]
            if ($result.status -eq 'failed') { throw $result.message }
            if ($result.status -eq 'deadline') {
                $remaining = @($conditions | Where-Object { "$architecture-$seed--$_.npz" -notin $result.seals.PSObject.Properties.Name })
                if ($remaining.Count) {
                    $retry = @(Invoke-Segment $architecture $seed $remaining 1)[-1]
                    if ($retry.status -ne 'complete') { throw "Bounded recovery is incomplete for $architecture seed $seed" }
                }
            }
            Status-Record "Verified all sealed conditions for $architecture seed $seed"
        }
    }
    if ($collaboration) {
        $localPeer = Join-Path (Split-Path $Work -Parent) 'task15-peer-cli/start_peer.py'
        $peerReceipts = @($collaboration.checkpoints | ForEach-Object { Join-Path $Work "segment-receipts/aie332-t15-$_.json" })
        $missing = @($peerReceipts | Where-Object { !(Test-Path -LiteralPath $_) })
        while ($missing.Count) {
            if (Test-Path -LiteralPath $localPeer) {
                & python $localPeer --collect-only --repository $repository
            } else {
                & python (Join-Path $repository 'scripts/task15_collaboration.py') collect $Work --kaggle $cli
            }
            if ($LASTEXITCODE -ne 0) { throw 'Collaborator retrieval or verification needs attention' }
            $missing = @($peerReceipts | Where-Object { !(Test-Path -LiteralPath $_) })
            if ($missing.Count) { Start-Sleep -Seconds 50 }
        }
        foreach ($receipt in $peerReceipts) {
            $row = Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json
            if ($row.status -ne 'complete' -or $row.seals.PSObject.Properties.Name.Count -ne 75 -or
                $row.launch.reference -notlike "$($collaboration.peer)/*") {
                throw 'Collaborator result does not match the frozen assignment'
            }
        }
    }
    Check-Budget 0
} finally { Pop-Location }
