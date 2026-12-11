@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PY=python"
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"

echo ============================================
echo  키 입력 JSON을 로컬 AI 리플레이 형식으로 변환
echo  JSON 파일을 이 BAT 파일 위로 끌어다 놓을 수 있습니다.
echo  출력은 원본 파일 옆에 저장되며 기존 파일을 덮어쓰지 않습니다.
echo ============================================
if not "%~1"=="" goto arguments

set "KEY_INPUT="
set /p "KEY_INPUT=JSON 파일 경로를 입력하거나 끌어다 놓은 뒤 Enter를 누르세요: "
if not defined KEY_INPUT exit /b 0
set "KEY_INPUT=%KEY_INPUT:"=%"
"%PY%" "%~dp0webclone\live\convert_keys.py" "%KEY_INPUT%"
goto finished

:arguments
"%PY%" "%~dp0webclone\live\convert_keys.py" %*

:finished
set "KEY_RESULT=%ERRORLEVEL%"
echo.
if "%KEY_RESULT%"=="0" echo 변환 명령이 완료되었습니다.
if not "%KEY_RESULT%"=="0" echo 변환에 실패했습니다. 위 원인을 확인하세요.
pause
exit /b %KEY_RESULT%
