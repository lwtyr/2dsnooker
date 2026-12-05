#!/usr/bin/env bash
# snookerlab 启动脚本（WSL / Linux / macOS）
#   用法: ./run.sh                  → 菜单
#         ./run.sh --demo --ascii   → 参数直接转发给 main.py
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
mkdir -p out

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "[错误] 找不到 $PY，请先安装 Python 3.9+（可用 PY=python ./run.sh 指定解释器）" >&2
  exit 1
fi
if ! "$PY" -c "import sys; raise SystemExit(0 if sys.version_info>=(3,9) else 1)"; then
  echo "[错误] Python 版本过低，需要 3.9 以上：$("$PY" -V 2>&1)" >&2
  exit 1
fi
if ! "$PY" -c "import numpy, cv2" >/dev/null 2>&1; then
  echo "[依赖] 缺少 numpy / opencv，正在安装 ..."
  "$PY" -m pip install -r requirements.txt || {
    echo "[错误] 依赖安装失败，可试: $PY -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple" >&2
    exit 1
  }
fi

if [ "$#" -gt 0 ]; then
  "$PY" main.py "$@"
  exit $?
fi

while true; do
  cat <<'MENU'
============================================================
   snookerlab  -  2D 斯诺克辅助瞄准器
============================================================
   1   环境自检            pytest + 分辨率扫描
   2   演示: 散开          有推荐路线（推荐先看这个）
   3   演示: 清彩          清彩阶段
   4   演示: 满盘          15 颗红球（no_plan 属正常）
   5   分析单张截图        输入图片路径
   6   批量分析目录        输入目录路径
   7   退出
   说明: WSL/Linux 只能跑以上无头模式；实盘截屏 + 悬浮层请在 Windows 桌面运行
============================================================
MENU
  read -r -p "  请选择: " sel || exit 0   # 输入结束（管道/EOF）就退出，避免空转
  case "$sel" in
    1)
      echo; echo "--- pytest ---"; "$PY" -m pytest tests/ -q
      echo; echo "--- 分辨率扫描 ---"; "$PY" tools/sweep_scale.py
      read -r -p "回车返回菜单 " _ || exit 0 ;;
    2) "$PY" main.py --demo --demo-scene open --ascii --save-png out/demo_open.png
       echo "标注图: out/demo_open.png"; read -r -p "回车返回菜单 " _ || exit 0 ;;
    3) "$PY" main.py --demo --demo-scene clearance --ascii --save-png out/demo_clearance.png
       echo "标注图: out/demo_clearance.png"; read -r -p "回车返回菜单 " _ || exit 0 ;;
    4) "$PY" main.py --demo --demo-scene rack --ascii --save-png out/demo_rack.png
       echo "标注图: out/demo_rack.png"; read -r -p "回车返回菜单 " _ || exit 0 ;;
    5) read -r -p "  图片路径: " img
       [ -n "$img" ] && "$PY" main.py --frame "${img%\"}" --ascii --save-png out/annot.png
       read -r -p "回车返回菜单 " _ || exit 0 ;;
    6) read -r -p "  目录路径: " dir
       [ -n "$dir" ] && "$PY" main.py --batch "${dir%\"}" --save-png out/batch
       read -r -p "回车返回菜单 " _ || exit 0 ;;
    7|q|Q) exit 0 ;;
    *) ;;
  esac
done
