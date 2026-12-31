# Training launcher (ASCII only to avoid PowerShell 5.1 encoding issues).
# Uses active python / repo .venv; override via -PythonExe or EVIM_PYTHON.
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

Write-Output "train start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') using $PythonExe"
& $PythonExe scripts\run_matrix.py --skip-done @ExtraArgs
$code = $LASTEXITCODE
Write-Output "train exit code: $code at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
exit $code
