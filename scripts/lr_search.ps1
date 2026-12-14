$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$torchEnv = Join-Path $root "..\_spike\.torch_env"
$env:PYTHONPATH = "$root\src;$torchEnv"
$python = "D:\anaconda3\python.exe"
Write-Output "lr search start: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
& $python scripts\run_lr_search.py 2>&1 | Tee-Object -FilePath results\lr_search.log
Write-Output "lr search end: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
