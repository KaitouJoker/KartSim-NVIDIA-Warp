@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "SCRIPT=%~dp0manage-models.ps1"
if not exist "%SCRIPT%" (
  echo manage-models.ps1 not found.
  echo Keep manage-models.bat and manage-models.ps1 in the kart-train folder.
  pause
  exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -File "%SCRIPT%" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" pause
exit /b %CODE%
