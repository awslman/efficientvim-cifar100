# Learning-rate probe launcher (ASCII only, no hard-coded interpreter paths).
param(
    [string]$PythonExe = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not $PythonExe) { $PythonExe = $env:EVIM_PYTHON }
if (-not $PythonExe -and (Test-Path (Join-Path $root ".venv\Scripts\python.exe"))) {
    $PythonExe = Join-Path $root ".venv\Scripts\python.exe"
}
if (-not $PythonExe) { $PythonExe = "python" }

Write-Output "lr probe start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') using $PythonExe"
& $PythonExe scripts\run_lr_search.py @ExtraArgs
$code = $LASTEXITCODE
Write-Output "lr probe exit code: $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
exit $code
