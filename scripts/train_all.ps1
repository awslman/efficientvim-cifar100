# Training launcher: no non-ASCII literals, paths built at runtime.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$torchEnv = Join-Path $root "..\_spike\.torch_env"
$env:PYTHONPATH = "$root\src;$torchEnv"
$python = "D:\anaconda3\python.exe"
Write-Output "train start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
& $python scripts\run_matrix.py --skip-done 2>&1 | Tee-Object -FilePath results\run_all.log
Write-Output "train end: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
