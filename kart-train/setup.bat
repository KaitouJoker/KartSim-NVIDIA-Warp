@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
rem Python 3.10+ and Node.js 22+ are installed from fast mirrors when missing; no admin rights needed.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0webclone\bootstrap.ps1"
if errorlevel 1 goto failed
set /p PY=<"%~dp0.cache\python-path.txt"
if exist "%~dp0.tools\node\node.exe" set "PATH=%~dp0.tools\node;%PATH%"
"%PY%" webclone\setup_env.py %*
pause
exit /b

:failed
echo.
echo Python 또는 Node.js를 설치하지 못했습니다. 위 오류 메시지를 확인한 뒤 이 파일을 다시 실행해 재시도하세요.
pause
exit /b 1
