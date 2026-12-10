@echo off
cd /d "%~dp0"
curl.exe -fsS --max-time 1 http://127.0.0.1:8501/_stcore/health >nul 2>&1
if not errorlevel 1 (
  start "" "http://127.0.0.1:8501"
  exit /b 0
)
if not exist ".conda\python.exe" (
  echo Run setup.cmd from Anaconda Prompt first.
  pause
  exit /b 1
)
if not exist "tools\ffmpeg\bin\ffprobe.exe" (
  echo Run setup.cmd to install FFmpeg.
  pause
  exit /b 1
)
".conda\python.exe" -B -m streamlit run app.py
if errorlevel 1 pause
