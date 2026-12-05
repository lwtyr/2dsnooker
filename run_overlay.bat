@echo off
setlocal
cd /d "%~dp0"
title Snooker Vision Overlay

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Python environment not found.
  echo Run setup_overlay.bat first, then launch this script again.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -c "import PySide6.QtWidgets, cv2, numpy, win32gui, pythoncom, pynput, yaml, mss" >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Required dependencies are missing.
  echo Run setup_overlay.bat to install them.
  pause
  exit /b 1
)

echo Snooker Vision Overlay
echo Keep the game window in front to show aiming lines.
echo F8: Show/Hide  F9: Recalibrate  F10: Aim mode  F11: Debug
echo Ctrl+Shift+Q: Exit  ^|  Right-click the tray icon for controls.
echo.

".venv\Scripts\python.exe" -m snooker_vision_overlay %*
set "overlay_exit_code=%errorlevel%"
if not "%overlay_exit_code%"=="0" (
  echo.
  echo [ERROR] Application exited with code %overlay_exit_code%.
  pause
)
exit /b %overlay_exit_code%
