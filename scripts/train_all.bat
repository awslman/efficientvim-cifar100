@echo off
chcp 65001 >/dev/null
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0train_all.ps1" %*
exit /b %ERRORLEVEL%
