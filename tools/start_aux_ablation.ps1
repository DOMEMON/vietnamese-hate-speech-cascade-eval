$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runnerPath = Join-Path $journalRoot 'tools\run_aux_ablation.py'
$configPath = Join-Path $journalRoot 'configs\aux_ablation_v1.json'
$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
$outputRoot = Join-Path $journalRoot $config.output_dir
$smokePath = Join-Path $journalRoot ($config.smoke_output_dir + '\suite_summary.json')
$readinessPath = Join-Path $journalRoot $config.readiness_path
if (-not (Test-Path -LiteralPath $smokePath) -or -not (Test-Path -LiteralPath $readinessPath)) {
    throw 'Complete auxiliary ablation preflight and the four-arm smoke first.'
}
$smoke = Get-Content -LiteralPath $smokePath -Raw -Encoding UTF8 | ConvertFrom-Json
$configHash = (Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash
if (-not $smoke.complete -or -not $smoke.smoke_only -or $smoke.test_loaded `
    -or -not $smoke.matched_subsets -or -not $smoke.matched_parameters `
    -or $smoke.lock.config_sha256 -ne $configHash) {
    throw 'Smoke does not match this frozen auxiliary ablation.'
}
$alreadyRunning = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($journalRoot) -and (
        $_.CommandLine.Contains('run_full.py') -or $_.CommandLine.Contains('run_pilot.py') -or
        $_.CommandLine.Contains('run_aux_ablation.py') -or $_.CommandLine.Contains('src.train_full') -or
        $_.CommandLine.Contains('src.train'))
}
if ($alreadyRunning) { throw 'A journal training process is already running.' }
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $outputRoot ('queue_stdout_' + $tag + '.log')
$stderr = Join-Path $outputRoot ('queue_stderr_' + $tag + '.log')
$queueProcess = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runnerPath + '"'), '--config', 'configs/aux_ablation_v1.json') `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$launch = @{ pid = $queueProcess.Id; experiment_id = $config.experiment_id; config_sha256 = $configHash;
    launched_at = (Get-Date).ToString('o'); stdout = $stdout; stderr = $stderr }
$launch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outputRoot 'launcher.json') -Encoding UTF8
$launch | ConvertTo-Json
