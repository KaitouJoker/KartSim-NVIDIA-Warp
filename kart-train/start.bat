@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if exist "%~dp0.cache\setup-ok" if exist "%~dp0.venv\Scripts\python.exe" goto run
echo ============================================
echo  최초 실행: Python, Node.js 및 게임 리소스를 준비합니다.
echo  중간에 중단되어도 start.bat을 다시 실행하면 이어서 진행됩니다.
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0webclone\bootstrap.ps1"
if errorlevel 1 goto failed
set /p SETUP_PY=<"%~dp0.cache\python-path.txt"
if exist "%~dp0.tools\node\node.exe" set "PATH=%~dp0.tools\node;%PATH%"
"%SETUP_PY%" webclone\setup_env.py
if errorlevel 1 goto failed

:run
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%~dp0.tools\node\node.exe" set "PATH=%~dp0.tools\node;%PATH%"
cd /d "%~dp0"
echo ============================================
echo  KartSim 학습 패널  http://127.0.0.1:8890/
echo  학습, 리플레이, 맵 구간 편집을 이 패널에서 열 수 있습니다.
echo  패널을 사용하는 동안 이 창을 닫지 마세요.
echo  이 창을 닫으면 모든 백그라운드 서비스와 하위 프로세스도 함께 종료됩니다.
echo ============================================
"%PY%" webclone\rl\panel.py --start-services %*
if errorlevel 1 pause
exit /b

:failed
echo.
echo 초기 설치에 실패했습니다. 위 오류 메시지를 확인한 뒤 start.bat을 다시 실행해 주세요.
pause
exit /b 1
