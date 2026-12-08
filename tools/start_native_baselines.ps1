$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runner = Join-Path $journalRoot 'tools\run_native_baselines.py'
$output = Join-Path $journalRoot 'experiments\native_baselines_v1'
$smoke = Get-Content -LiteralPath (Join-Path $journalRoot 'experiments\native_baselines_smoke_v1\suite_summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$lockHash = (Get-FileHash -LiteralPath (Join-Path $output 'suite_lock.json') -Algorithm SHA256).Hash
if (-not $smoke.complete -or -not $smoke.smoke_only -or $smoke.test_loaded -or $smoke.lock_sha256 -ne $lockHash) {
    throw 'Both matching real-model smoke runs must pass.'
}
$active = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and ($_.CommandLine.Contains('src.train') -or $_.CommandLine.Contains('run_native_baselines.py') -or
    $_.CommandLine.Contains('run_native_span_weight.py') -or $_.CommandLine.Contains('run_vicorpreviews_native.py') -or
    $_.CommandLine.Contains('run_full.py') -or $_.CommandLine.Contains('run_aux_ablation.py') -or
    $_.CommandLine.Contains('run_content_controls.py') -or $_.CommandLine.Contains('diagnose_native_gradients.py'))
}
if ($active) { throw 'A journal GPU queue/worker is already active.' }
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $output ('supervisor_' + $tag + '.log')
$stderr = Join-Path $output ('supervisor_' + $tag + '.err.log')
$process = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runner + '"')) `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
@{ pid = $process.Id; stdout = $stdout; stderr = $stderr; experiment = 'native_baselines_v1' } | ConvertTo-Json
