@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [오류] .venv 가상환경을 찾을 수 없습니다. 먼저 start.bat을 한 번 실행해 학습 환경을 설치해 주세요.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" "webclone\rl\gpu_matrix_benchmark.py" --rollout 256 --apply %*
echo.
pause
