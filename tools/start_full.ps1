$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runnerPath = Join-Path $journalRoot 'tools\run_full.py'
$outputRoot = Join-Path $journalRoot 'experiments\full_dev_v1'
$smokePath = Join-Path $journalRoot 'experiments\full_dev_smoke_v1\suite_summary.json'
$readinessPath = Join-Path $journalRoot 'audits\full_dev_readiness_20261009.json'
if (-not (Test-Path -LiteralPath $smokePath) -or -not (Test-Path -LiteralPath $readinessPath)) {
    throw 'Complete full-data preflight and the new smoke suite first.'
}
$smoke = Get-Content -LiteralPath $smokePath -Raw -Encoding UTF8 | ConvertFrom-Json
$configHash = (Get-FileHash -LiteralPath (Join-Path $journalRoot 'configs\full_dev_v1.json') -Algorithm SHA256).Hash
$dataHash = (Get-FileHash -LiteralPath (Join-Path $journalRoot 'data\processed\pilot_v1\manifest.json') -Algorithm SHA256).Hash
if (-not $smoke.smoke_only -or -not $smoke.matched_multitask_parameters -or -not $smoke.matched_subsets -or $smoke.test_loaded `
    -or $smoke.config_sha256 -ne $configHash -or $smoke.data_manifest_sha256 -ne $dataHash) {
    throw 'Smoke results do not match the required controls and frozen inputs.'
}
$alreadyRunning = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($journalRoot) -and (
        $_.CommandLine.Contains('run_full.py') -or $_.CommandLine.Contains('run_pilot.py') -or
        $_.CommandLine.Contains('src.train_full') -or $_.CommandLine.Contains('src.train'))
}
if ($alreadyRunning) { throw 'A journal training process is already running.' }
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$queueProcess = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runnerPath + '"'), '--config', 'configs/full_dev_v1.json') `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $outputRoot 'queue_stdout.log') `
    -RedirectStandardError (Join-Path $outputRoot 'queue_stderr.log')
$launch = @{ pid = $queueProcess.Id; experiment_id = 'target_evidence_full_dev_v1_20261009'; config_sha256 = $configHash; data_manifest_sha256 = $dataHash }
$launch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outputRoot 'launcher.json') -Encoding UTF8
$launch | ConvertTo-Json
