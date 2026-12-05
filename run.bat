@echo off
chcp 65001 >nul 2>nul
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title snookerlab - 2D 斯诺克辅助瞄准器
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist out mkdir out >nul 2>nul

rem ======================= 找 Python =======================
set "PY="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
  python -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo [错误] 没找到 Python。请先安装 Python 3.10 以上版本（安装时勾选 Add python.exe to PATH）。
  echo        下载: https://www.python.org/downloads/windows/
  echo.
  pause
  exit /b 1
)
%PY% -c "import sys; raise SystemExit(0 if sys.version_info>=(3,9) else 1)" >nul 2>nul
if errorlevel 1 (
  echo [错误] Python 版本过低，需要 3.9 以上。当前版本：
  %PY% -c "import sys; print(sys.version)"
  echo.
  pause
  exit /b 1
)

rem ======================= 依赖自检 =======================
%PY% -c "import numpy, cv2" >nul 2>nul
if errorlevel 1 (
  echo [依赖] 首次运行，正在安装 numpy / opencv ...
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 (
    echo.
    echo [错误] 依赖安装失败。可先执行： %PY% -m pip install --upgrade pip
    echo        离线环境可换源： %PY% -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo.
    pause
    exit /b 1
  )
)
%PY% -c "import pytest" >nul 2>nul
if errorlevel 1 (
  echo [依赖] 缺少 pytest（自检用），正在安装 ...
  %PY% -m pip install pytest
)

rem ======================= 带参数直接执行 =======================
if not "%~1"=="" goto run_args
goto menu

:run_args
echo 执行: %PY% main.py %*
echo.
%PY% main.py %*
set "RC=%errorlevel%"
echo.
echo (退出码 %RC%)
pause
exit /b %RC%

rem ======================= 菜单 =======================
:menu
cls
echo ============================================================
echo    snookerlab  -  2D 斯诺克辅助瞄准器
echo    %~dp0
echo ============================================================
echo    1   环境自检            pytest + 分辨率扫描
echo    2   演示: 散开          有推荐路线（推荐先看这个）
echo    3   演示: 清彩          清彩阶段
echo    4   演示: 满盘          15 颗红球（结果为 no_plan 属正常）
echo    5   分析单张截图        可把图片直接拖进本窗口
echo    6   批量分析目录        可把目录直接拖进本窗口
echo    7   列出游戏窗口        --list-windows
echo    8   实盘: 按窗口标题    自动定位 + 悬浮层
echo    9   实盘: 手动区域      X Y W H + 悬浮层
echo    0   退出
echo.
echo    说明: 实时悬浮层必须在 Windows 桌面运行；WSL 里只能用 1-6。
echo.
choice /c 1234567890 /n /m "  请选择: "
set "SEL=!errorlevel!"
if "!SEL!"=="1" goto selfcheck
if "!SEL!"=="2" goto demo_open
if "!SEL!"=="3" goto demo_clear
if "!SEL!"=="4" goto demo_rack
if "!SEL!"=="5" goto frame_one
if "!SEL!"=="6" goto batch_dir
if "!SEL!"=="7" goto win_list
if "!SEL!"=="8" goto live_title
if "!SEL!"=="9" goto live_region
goto quit

:selfcheck
echo.
echo --- pytest ---
%PY% -m pytest tests/ -q
echo.
echo --- 分辨率扫描（期望每行 OK）---
%PY% tools/sweep_scale.py
echo.
echo 如果 pytest 不是 47 passed 或扫描有非 OK 行，把上面的输出发我。
pause
goto menu

:demo_open
echo.
%PY% main.py --demo --demo-scene open --ascii --save-png out\demo_open.png
echo.
echo 标注图: out\demo_open.png
pause
goto menu

:demo_clear
echo.
%PY% main.py --demo --demo-scene clearance --ascii --save-png out\demo_clearance.png
echo.
echo 标注图: out\demo_clearance.png
pause
goto menu

:demo_rack
echo.
%PY% main.py --demo --demo-scene rack --ascii --save-png out\demo_rack.png
echo.
echo 标注图: out\demo_rack.png
pause
goto menu

:frame_one
echo.
set "IMG="
set /p "IMG=  把图片拖进本窗口后回车（或输入完整路径）: "
if not defined IMG goto menu
set IMG=!IMG:"=!
%PY% main.py --frame "!IMG!" --ascii --save-png out\annot.png
echo.
echo 标注图: out\annot.png
pause
goto menu

:batch_dir
echo.
set "DIR="
set /p "DIR=  把目录拖进本窗口后回车（或输入路径）: "
if not defined DIR goto menu
set DIR=!DIR:"=!
%PY% main.py --batch "!DIR!" --save-png out\batch
echo.
echo 标注图目录: out\batch
pause
goto menu

:win_list
echo.
%PY% main.py --list-windows
echo.
pause
goto menu

:live_title
echo.
echo --- 当前候选窗口 ---
%PY% main.py --list-windows
echo.
set "T="
set /p "T=  输入窗口标题关键字（例如: QQ游戏 或 桌球）: "
if not defined T goto menu
echo.
echo  悬浮层热键: 1-6 锁袋口  0 自动  G 点选目标球  Q 打彩球  P 解围
echo              V 鬼球  R 重识别  X 穿透  T 隐藏  F8 进球  F9 丢球  Esc 退出
echo.
%PY% main.py --window-title "!T!"
echo.
echo (已退出实盘模式，退出码 %errorlevel%)
pause
goto menu

:live_region
echo.
echo  提示: 用系统截图工具或 7 号菜单确认游戏窗口的位置和大小
set "R="
set /p "R=  输入捕获区域 X Y W H（空格分隔，例如 0 0 1600 900）: "
if not defined R goto menu
echo.
%PY% main.py --region !R!
echo.
echo (已退出实盘模式，退出码 %errorlevel%)
pause
goto menu

:quit
endlocal
exit /b 0
