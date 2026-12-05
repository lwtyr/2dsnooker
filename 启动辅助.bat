@echo off
setlocal
cd /d "%~dp0"
call "%~dp0run_overlay.bat" %*
exit /b %errorlevel%
