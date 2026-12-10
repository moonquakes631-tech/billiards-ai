@echo off
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
set "BILLIARDS_SETUP_EXIT=%ERRORLEVEL%"
if not "%BILLIARDS_SETUP_EXIT%"=="0" pause
exit /b %BILLIARDS_SETUP_EXIT%
