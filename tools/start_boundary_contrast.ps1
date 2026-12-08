$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$output = Join-Path $root 'experiments\boundary_contrast_v1'
$smoke = Get-Content -LiteralPath (Join-Path $root 'experiments\boundary_contrast_smoke_v1\suite_summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$hash = (Get-FileHash -LiteralPath (Join-Path $output 'suite_lock.json') -Algorithm SHA256).Hash
if (-not $smoke.complete -or -not $smoke.recovery_verified -or $smoke.test_loaded -or -not $smoke.smoke_only -or $smoke.lock_sha256 -ne $hash) {
    throw 'Three matching smokes and both exact recovery probes must pass.'
}
if (Test-Path -LiteralPath (Join-Path $output 'STOP_REQUESTED')) { throw 'Explicit resume required before clearing pause marker.' }
$active = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and ($_.CommandLine.Contains('src.train') -or $_.CommandLine.Contains('run_boundary_contrast.py') -or
    $_.CommandLine.Contains('run_linear_span.py') -or $_.CommandLine.Contains('run_native_baselines.py') -or
    $_.CommandLine.Contains('run_native_span_weight.py') -or $_.CommandLine.Contains('run_frozen_evidence_probe.py'))
}
if ($active) { throw 'Another NLP training queue is active.' }
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$process = Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') `
    -ArgumentList @('-u', ('"' + (Join-Path $root 'tools\run_boundary_contrast.py') + '"')) `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $output ('supervisor_' + $tag + '.log')) `
    -RedirectStandardError (Join-Path $output ('supervisor_' + $tag + '.err.log'))
@{ pid = $process.Id; experiment = 'boundary_contrast_v1'; output = $output } | ConvertTo-Json
