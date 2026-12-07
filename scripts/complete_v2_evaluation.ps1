param(
    [Parameter(Mandatory)][string]$Work,
    [ValidateRange(2,3)][int]$QualificationVersion = 2
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$cli = Join-Path (Split-Path $Work -Parent) 'kaggle-cli\Scripts\kaggle.exe'
$owner = 'zeyadsaid777'
$env:PYTHONPATH = Join-Path $repo 'src'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'

function Run-Python($script, [string[]]$argv) {
    & python (Join-Path $PSScriptRoot $script) @argv
    if ($LASTEXITCODE -ne 0) { throw "$script failed with exit code $LASTEXITCODE" }
}

function Confirm-PrivateInput([string]$slug) {
    $path = Join-Path $Work "remote-input-$slug"
    & $cli datasets metadata "$owner/$slug" -p $path
    if ($LASTEXITCODE -ne 0) { throw "Cannot verify privacy for $slug" }
    $remote = (Get-Content -LiteralPath (Join-Path $path 'dataset-metadata.json') -Raw | ConvertFrom-Json).info
    if (!$remote.isPrivate -or $remote.ownerUser -ne $owner -or $remote.datasetSlug -ne $slug) {
        throw "Unapproved input identity or access for $slug"
    }
}

function Publish-PrivateInput([string]$slug, [string]$folder) {
    $marker = Join-Path $Work "upload-$slug.txt"
    $status = & $cli datasets status "$owner/$slug" 2>&1
    if ($LASTEXITCODE -ne 0) {
        if (!$folder -or (Test-Path -LiteralPath $marker) -or ($status -join ' ') -notmatch '403 Client Error|404 Client Error') {
            throw "Existing or requested input is unavailable for $slug"
        }
        New-Item -ItemType File -Path $marker -Value (Get-Date -Format o) | Out-Null
        Push-Location -LiteralPath $Work
        try {
            & $cli datasets create -p $folder -q
            if ($LASTEXITCODE -ne 0) { throw "Input upload outcome is uncertain for $slug" }
        } finally { Pop-Location }
    }
    for ($check = 0; $check -lt 20; $check++) {
        $status = & $cli datasets status "$owner/$slug"
        if ($LASTEXITCODE -eq 0 -and "$status" -eq 'ready') {
            Confirm-PrivateInput $slug
            return
        }
        if ("$status" -match 'error|failed') { throw "Kaggle input preparation failed for $slug" }
        Start-Sleep -Seconds 30
    }
    throw "Kaggle input $slug did not become ready within the bounded check"
}

Push-Location -LiteralPath $repo
try {
    $reference = "$owner/aie332-t15-steward-t4host/$QualificationVersion"
    if ($QualificationVersion -eq 3) {
        $original = & $cli kernels status "$owner/aie332-t15-steward-t4host/2"
        if ($LASTEXITCODE -ne 0 -or "$original" -notmatch 'KernelWorkerStatus.(CANCEL_ACKNOWLEDGED|ERROR)') {
            throw 'Cannot follow a replacement while the original qualification could still run'
        }
    }
    $last = ''
    $failures = 0
    while ($true) {
        $status = & $cli kernels status $reference
        if ($LASTEXITCODE -ne 0) {
            $failures++
            if ($failures -ge 3) { throw "Cannot recover status for the existing $reference" }
        } else {
            $failures = 0
            if ($last -ne "$status") { "$(Get-Date -Format o) $status"; $last = "$status" }
            if ("$status" -match 'KernelWorkerStatus.COMPLETE') { break }
            if ("$status" -notmatch 'KernelWorkerStatus.(QUEUED|RUNNING)') { throw "Steward qualification failed: $status" }
        }
        Start-Sleep -Seconds 55
    }
    $preflight = Join-Path $Work 't4-preflight-out'
    & $cli kernels output $reference -p $preflight --file-pattern '^steward-preflight\.json$' --quiet
    if ($LASTEXITCODE -ne 0) { throw 'Could not retrieve the existing steward qualification receipt' }
    $base = @('--work', $Work, '--owner', $owner)
    $lock = Join-Path $Work 'pixels/task15-lock.json'
    if (!(Test-Path -LiteralPath $lock)) {
        Run-Python 'stage_v2_evaluation.py' (@('lock') + $base + @('--steward', (Join-Path $preflight 'steward-preflight.json')))
    }
    Confirm-PrivateInput 'aie332-t14-v2-source'
    Confirm-PrivateInput 'aie332-t13-v2-source'
    Publish-PrivateInput 'aie332-t15-v2-pixels' ''
    Publish-PrivateInput 'aie332-t15-v2-models' 'models'
    Run-Python 'stage_v2_evaluation.py' (@('jobs') + $base)
    & (Join-Path $PSScriptRoot 'run_v2_kaggle.ps1') -Work $Work

    if (!(Test-Path -LiteralPath (Join-Path $Work 'matrix-upload/task15-matrix.json'))) {
        Run-Python 'steward_v2_evaluation.py' (@('matrix') + $base)
    }
    Publish-PrivateInput 'aie332-t15-v2-seals' 'matrix-upload'
    Run-Python 'steward_v2_evaluation.py' (@('verify-job') + $base)
    & (Join-Path $PSScriptRoot 'run_v2_kaggle.ps1') -Work $Work -Stage VerifySeals
    $verified = Join-Path $Work 'out-aie332-t15-seal-verifier/task15-verified-matrix.json'
    if (!(Test-Path -LiteralPath (Join-Path $Work 'labels-upload/task15-scoring-approval.json'))) {
        $digest = (Get-FileHash -LiteralPath $verified -Algorithm SHA256).Hash.ToLowerInvariant()
        Run-Python 'steward_v2_evaluation.py' (@('labels') + $base + @('--receipt-sha', $digest))
    }
    Publish-PrivateInput 'aie332-t15-v2-steward-labels' 'labels-upload'
    Run-Python 'steward_v2_evaluation.py' (@('score-job') + $base)
    & (Join-Path $PSScriptRoot 'run_v2_kaggle.ps1') -Work $Work -Stage Score

    $output = Join-Path $Work 'verified-aggregate'
    if (!(Test-Path -LiteralPath $output)) {
        Run-Python 'report_v2_evaluation.py' @('--scoring', (Join-Path $Work 'out-aie332-t15-locked-steward'),
                                               '--work', $Work, '--output', $output)
    }
} finally { Pop-Location }
