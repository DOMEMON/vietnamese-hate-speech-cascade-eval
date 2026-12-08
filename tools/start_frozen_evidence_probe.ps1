$ErrorActionPreference = 'Stop'
$journalRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$pythonExe = Join-Path $journalRoot '.venv\Scripts\python.exe'
$runner = Join-Path $journalRoot 'tools\run_frozen_evidence_probe.py'
$output = Join-Path $journalRoot 'experiments\frozen_evidence_probe_v1'
$small = Get-Content -LiteralPath (Join-Path $journalRoot 'experiments\frozen_evidence_probe_smoke_v1\suite_summary.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$hash = (Get-FileHash -LiteralPath (Join-Path $output 'suite_lock.json') -Algorithm SHA256).Hash
if (-not $small.complete -or -not $small.recovery_verified -or $small.test_loaded -or $small.lock_sha256 -ne $hash) {
    throw 'Real-model smoke and exact feature recovery must pass.'
}
if (Test-Path -LiteralPath (Join-Path $output 'STOP_REQUESTED')) { throw 'Stop marker exists; clear only after explicit resume.' }
$active = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and ($_.CommandLine.Contains('run_frozen_evidence_probe.py') -or $_.CommandLine.Contains('src.train') -or
    $_.CommandLine.Contains('run_linear_span.py') -or $_.CommandLine.Contains('run_native_baselines.py') -or
    $_.CommandLine.Contains('run_native_span_weight.py') -or $_.CommandLine.Contains('run_vicorpreviews_native.py') -or
    $_.CommandLine.Contains('run_aux_ablation.py') -or $_.CommandLine.Contains('run_content_controls.py'))
}
if ($active) { throw 'A journal worker/supervisor is already active.' }
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$process = Start-Process -FilePath $pythonExe -ArgumentList @('-u', ('"' + $runner + '"')) `
    -WorkingDirectory $journalRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $output ('supervisor_' + $tag + '.log')) `
    -RedirectStandardError (Join-Path $output ('supervisor_' + $tag + '.err.log'))
@{ pid = $process.Id; experiment = 'frozen_evidence_probe_v1'; head_probes = 9; full_encoder_runs = 0 } | ConvertTo-Json
