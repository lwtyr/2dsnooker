# 使用说明（USAGE）

## 0. 最省事的方式：用启动脚本

- **Windows**：双击 `run.bat` → 菜单选项 1 是环境自检，2~4 是演示场景，5/6 分析截图（可直接把图片或目录拖进窗口），8/9 进实盘。
  它还会自动找 Python、自动补齐 numpy / opencv / pytest。
- **WSL / Linux**：`./run.sh`（同款菜单）；也可以 `./run.sh --demo --ascii` 直接把参数转发给 `main.py`。

下面 1~4 节是等价的命令行用法，想精细控制参数时用。

## 0b. 先确认环境（WSL 或 Windows 都行）

```bash
cd /mnt/d/QQGame/snooker            # Windows 上就是 D:\QQGame\snooker
python3 -m pip install -r requirements.txt      # 实际只用 numpy + opencv + pytest
python3 -m pytest tests/ -q                     # 期望 47 passed
python3 tools/sweep_scale.py                    # 期望 5 行全部 OK（22/22）
```

`main.py` 的所有模式都在 `snookerlab/` 里，无需安装；`pip install -e .` 可跳过。
WSL 里能跑：测试、`--demo`、`--frame`、`--batch`、`--video`。
**只有实时截屏 + 桌面悬浮层必须在 Windows 的 Python 下跑**（WSL 没有屏幕捕获与 Win32 分层窗口）。

## 1. 无头看效果：三张合成场景

```bash
python main.py --demo --demo-scene open      --ascii --save-png demo_open.png
python main.py --demo --demo-scene clearance --ascii --save-png demo_clearance.png
python main.py --demo --demo-scene rack      --ascii         # 满盘，正常结果是 no_plan
```

输出三样东西：
- 一行 JSON 摘要（`state/phase/reds/balls/plan/alternatives`）
- ASCII 台面图（`R红 Y黄 g绿 n棕 B蓝 P粉 K黑 W白 O袋 @目标袋 +鬼球 .母球路线`）
- 标注 PNG（青框=台面，彩圈=检测到的球，黄线=母球路线，白圈=鬼球，实心点=接触点）

## 2. 用真实截图验证识别

```bash
python main.py --frame shot.png --ascii --save-png shot_annot.png   # 单张
python main.py --batch D:\shots --limit 50                          # 批量（汇总 p50/p90 耗时）
python tools/dump_mask.py shot.png mask.png                         # 掩膜/台面/袋口可视化排错
```

截图来源不限：PrintScreen、Win+Shift+S、游戏自带截图都行，png/jpg/bmp 均可。
单张图模式默认重复喂 8 帧（跟踪器要连续帧才能确认球），可用 `--frames N` 调整。

## 3. 实盘使用（在 Windows 桌面，游戏所在系统）

```powershell
cd D:\QQGame\snooker
py -3 -m pip install -r requirements.txt
py -3 main.py --list-windows              # 先列候选窗口标题与矩形
py -3 main.py --window-title "QQ游戏"      # 按标题自动定位（推荐）
py -3 main.py --region 0 0 1600 900       # 或手动指定区域 X Y W H
```

- 悬浮层默认**点击穿透**，不挡操作；`X` 可切换穿透、`T` 隐藏。
- 热键：`1-6` 锁定袋口 · `0` 恢复自动 · `G` 鼠标点选目标球 · `Q` 本杆打彩球 ·
  `W` 强制红球 · `P` 库边解围 · `V` 鬼球开关 · `R` 重识别 · `F8` 记进球 · `F9` 记丢球 · `Esc` 退出。
- 无界面跑法：`--no-overlay`（只看日志）；悬浮层内容无头验证：`--save-layer layer.png`。
- 每 5 秒打印一行状态：`state / 帧耗时 p50 / 球数 / 当前建议`。
- `F8`/`F9` 的反馈写到 `~/.snookerlab/shots.jsonl`（以后用来标定参数）。
- 调参：命令行 `--analysis-width 1280 --fps 20 --max-cushions 1`；
  或写配置文件 `%USERPROFILE%\.snookerlab\config.json`（`.snookerlab/config.json` on WSL）：

```json
{ "vision": { "analysis_width": 1280 }, "planner": { "max_cushions": 1, "min_chance": 0.35 } }
```

缺失的键自动取默认值，越界值会被夹回合理区间。

## 4. 常见现象与处理

| 现象 | 原因 / 处理 |
| --- | --- |
| 启动头几秒 `state=settling`、球数偏少 | 跟踪器需要连续 2 帧确认 + 3 帧稳定；稳定后才给瞄准线，属正常 |
| 一直提示“台面被遮挡” | 游戏内 UI 面板盖住台面超过 28%；收起面板，或调 `vision.occlusion_block_ratio` |
| 球数不对、白球找不到 | 先 `tools/dump_mask.py` 看掩膜；确认游戏窗口没有被缩放（缩放会改变球径/球距关系） |
| 悬浮层不出现 | 必须在 Windows 桌面运行；游戏若为独占全屏请改窗口化/无边框；按 `X` 切换穿透 |
| 帧耗时 100~150 ms | 正常（1600×900 输入、960 分析宽度）；要更快用 `--analysis-width 800` |
| `--demo` 显示 `no_plan` | 满盘场景正常（母球到红球堆的路线被挡），换 `--demo-scene open` 看有路线的样子 |

## 5. 建议的上手顺序

1. 第 0 步的环境自检（`pytest` + `sweep_scale`）
2. 第 1 步的 `--demo open` / `--demo clearance` 看识别与规划是否符合预期
3. 第 2 步用一两张真实截图验证识别
4. 都正常后再做实盘（第 3 步）——首次实盘重点看：台面四角是否贴合击球区、球数是否 22、建议是否合理

## 6. 已知限制

- 成功率/力度是启发式，用于排序提示，不是物理仿真。
- 球堆晶格拟合依赖“球距 = 球直径（相切）”的前提，游戏窗口被非等比缩放时会退化。
- 只做像素分析与叠加显示：不读内存、不注入、不改游戏文件。
