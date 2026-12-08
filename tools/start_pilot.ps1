$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runnerPath = Join-Path $journalRoot 'tools\run_pilot.py'
$outputRoot = Join-Path $journalRoot 'experiments\pilot_v1'
$smokePath = Join-Path $journalRoot 'experiments\smoke_v1\suite_summary.json'
if (-not (Test-Path -LiteralPath $smokePath)) { throw 'Complete the smoke suite before starting training.' }
$smoke = Get-Content -LiteralPath $smokePath -Raw -Encoding UTF8 | ConvertFrom-Json
$configHash = (Get-FileHash -LiteralPath (Join-Path $journalRoot 'configs\pilot_v1.json') -Algorithm SHA256).Hash
$dataHash = (Get-FileHash -LiteralPath (Join-Path $journalRoot 'data\processed\pilot_v1\manifest.json') -Algorithm SHA256).Hash
if (-not $smoke.matched_multitask_parameters -or -not $smoke.matched_subsets -or $smoke.test_loaded) {
    throw 'The smoke suite did not validate the required controls.'
}
if ($smoke.config_sha256 -ne $configHash -or $smoke.data_manifest_sha256 -ne $dataHash) {
    throw 'Config or data changed after the smoke suite.'
}
$alreadyRunning = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($runnerPath)
}
if ($alreadyRunning) { throw 'A pilot queue is already running.' }
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$pilotProcess = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runnerPath + '"'), '--config', 'configs/pilot_v1.json') `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $outputRoot 'queue_stdout.log') `
    -RedirectStandardError (Join-Path $outputRoot 'queue_stderr.log')
$launch = @{ pid = $pilotProcess.Id; protocol_id = 'target_evidence_pilot_v1_20261009'; config_sha256 = $configHash; data_manifest_sha256 = $dataHash }
$launch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outputRoot 'launcher.json') -Encoding UTF8
$launch | ConvertTo-Json
