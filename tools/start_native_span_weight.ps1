$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runner = Join-Path $journalRoot 'tools\run_native_span_weight.py'
$output = Join-Path $journalRoot 'experiments\native_span_weight_v1'
$smokePath = Join-Path $journalRoot 'experiments\native_span_weight_smoke_v1\suite_summary.json'
$smoke = Get-Content -LiteralPath $smokePath -Raw -Encoding UTF8 | ConvertFrom-Json
$lockHash = (Get-FileHash -LiteralPath (Join-Path $output 'suite_lock.json') -Algorithm SHA256).Hash
if (-not $smoke.complete -or -not $smoke.smoke_only -or -not $smoke.paired_initialization_verified -or
    $smoke.test_loaded -or $smoke.lock_sha256 -ne $lockHash) {
    throw 'A complete matching real-model smoke is required.'
}
$active = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and ($_.CommandLine.Contains('src.train') -or
    $_.CommandLine.Contains('run_native_span_weight.py') -or
    $_.CommandLine.Contains('run_vicorpreviews_native.py') -or
    $_.CommandLine.Contains('run_full.py') -or $_.CommandLine.Contains('run_aux_ablation.py') -or
    $_.CommandLine.Contains('run_content_controls.py') -or $_.CommandLine.Contains('run_pilot.py') -or
    $_.CommandLine.Contains('diagnose_native_gradients.py') -or $_.CommandLine.Contains('evaluate_native_aux_dev.py'))
}
if ($active) { throw 'Another journal GPU worker/queue is active.' }
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $output ('supervisor_' + $tag + '.log')
$stderr = Join-Path $output ('supervisor_' + $tag + '.err.log')
$process = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runner + '"')) `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
@{ pid = $process.Id; stdout = $stdout; stderr = $stderr; experiment = 'native_span_weight_v1' } | ConvertTo-Json
