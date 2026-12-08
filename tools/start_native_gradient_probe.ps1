$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = Join-Path $root '.venv\Scripts\python.exe'
$runner = Join-Path $root 'tools\diagnose_native_gradients.py'
$output = Join-Path $root 'experiments\native_gradient_probe_v1'
$smoke = Get-Content -LiteralPath (Join-Path $output 'smoke\result.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$hash = (Get-FileHash -LiteralPath (Join-Path $output 'probe_lock.json') -Algorithm SHA256).Hash
if (-not $smoke.complete -or -not $smoke.inputs_unchanged -or $smoke.lock_sha256 -ne $hash) {
    throw 'A complete, matching real-model smoke is required.'
}
$active = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" | Where-Object {
    $_.CommandLine -and ($_.CommandLine.Contains('diagnose_native_gradients.py') -or
    $_.CommandLine.Contains('src.train') -or $_.CommandLine.Contains('run_vicorpreviews_native.py') -or
    $_.CommandLine.Contains('run_full.py') -or $_.CommandLine.Contains('run_aux_ablation.py') -or
    $_.CommandLine.Contains('run_content_controls.py'))
}
if ($active) { throw 'A journal GPU worker/queue is already active.' }
$tag = Get-Date -Format 'yyyyMMdd_HHmmss'
$stdout = Join-Path $output ('supervisor_' + $tag + '.log')
$stderr = Join-Path $output ('supervisor_' + $tag + '.err.log')
$process = Start-Process -FilePath $python -ArgumentList @('-u', ('"' + $runner + '"')) `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
@{ pid = $process.Id; stdout = $stdout; stderr = $stderr; scope = 'read-only native gradient diagnostic' } | ConvertTo-Json
