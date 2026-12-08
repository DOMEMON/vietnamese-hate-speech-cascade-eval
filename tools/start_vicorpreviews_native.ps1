$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runnerPath = Join-Path $journalRoot 'tools\run_vicorpreviews_native.py'
$configPath = Join-Path $journalRoot 'configs\vicorpreviews_native_v1.json'
$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json
$outputRoot = Join-Path $journalRoot $config.output_dir
$smoke = Get-Content -LiteralPath (Join-Path $journalRoot ($config.smoke_output_dir + '\suite_summary.json')) -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $smoke.complete -or -not $smoke.smoke_only -or $smoke.test_loaded -or
    -not $smoke.paired_initialization_verified -or
    $smoke.lock.config_sha256 -ne (Get-FileHash -LiteralPath $configPath -Algorithm SHA256).Hash) {
    throw 'Complete matching native smoke and paired initialization verification required.'
}
$alreadyRunning = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and $_.CommandLine.Contains($journalRoot) -and (
        $_.CommandLine.Contains('src.train') -or $_.CommandLine.Contains('run_vicorpreviews_native.py') -or
        $_.CommandLine.Contains('run_content_controls.py') -or $_.CommandLine.Contains('run_aux_ablation.py') -or
        $_.CommandLine.Contains('run_full.py') -or $_.CommandLine.Contains('run_pilot.py') -or
        $_.CommandLine.Contains('evaluate_native_aux_dev.py'))
}
if ($alreadyRunning) { throw 'A journal GPU queue/evaluation is already active.' }
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $outputRoot ('queue_stdout_' + $tag + '.log')
$stderr = Join-Path $outputRoot ('queue_stderr_' + $tag + '.log')
$process = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runnerPath + '"')) `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$launch = @{ pid = $process.Id; experiment_id = $config.experiment_id;
    launched_at = (Get-Date).ToString('o'); stdout = $stdout; stderr = $stderr }
$launch | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outputRoot 'launcher.json') -Encoding UTF8
$launch | ConvertTo-Json
