# Windows PowerShell: set up a virtual environment, run the tests, then reproduce the study.
#   .\run_all.ps1            full run, 30 to 60 minutes, writes to results_rerun\ (the shipped results\ stay untouched)
#   .\run_all.ps1 -Quick     smoke test, a few minutes, writes to results_quick\
#   .\run_all.ps1 -Jobs 4    more parallel workers (default 2)
param([switch]$Quick, [int]$Jobs = 2)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Check-Step($what) {
    if ($LASTEXITCODE -ne 0) { Write-Error "$what failed (exit code $LASTEXITCODE)"; exit $LASTEXITCODE }
}

$py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
    Check-Step "creating the virtual environment"
}
if (-not (Test-Path $py)) { Write-Error "No Python found. Install Python 3.11 or newer from python.org and run again."; exit 1 }

& $py -m pip install -r requirements.txt
Check-Step "pip install"
& $py -m pytest -q
Check-Step "the tests"

if ($Quick) { $out = "results_quick"; $extra = @("--quick") } else { $out = "results_rerun"; $extra = @() }
& $py scripts\run_all.py @extra --results $out --jobs $Jobs
Check-Step "the study"
Write-Host "Done. Results are in $out\ (compare with the shipped results\)."
