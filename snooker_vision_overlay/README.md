# 2D 斯诺克纯视觉辅助瞄准系统

这是技术开发文档对应的 Windows 实现。程序只使用桌面截图、窗口坐标和鼠标位置分析画面；不访问游戏进程内存，不注入、不 Hook、不自动操作击球。

新实现位于 `snooker_vision_overlay/`，原有 `snookerlab/` 和根目录 `main.py` 保留。请通过下述新入口启动。

## 安装与启动

需要 Windows 10 2004 或更高版本 / Windows 11，64 位 Python 3.10+。推荐使用普通窗口或无边框窗口模式，独占全屏不保证覆盖层可见。

在项目目录运行：

```bat
setup_overlay.bat
run_overlay.bat --list-windows
run_overlay.bat --window-title "实际游戏窗口标题"
```

启动后会显示“运行状态”面板，说明等待窗口、失焦、未识别台面或白球等情况。QQ 的球桌可能是无标题的所属对话框，程序会继承同进程主窗口标题用于匹配，同时采集实际球桌客户区。面板可从已检测的标题中选择游戏窗口；切回游戏后开始识别。关闭面板仍在托盘运行，双击托盘图标可重新打开。同一目录的新版程序限制为单实例；从旧版升级时先按 `Ctrl+Shift+Q` 退出旧进程，再重新启动。

`--window-title` 是不区分大小写的标题子串。没有指定时，匹配配置里的“斯诺克”“桌球”。多个匹配窗口且没有一个处于前台时暂停，避免误选。切回目标窗口后自动开始；最小化、失焦、关闭时隐藏覆盖层。建议首次运行用 `--log-level DEBUG` 排查识别和截图问题。

运行演示（无需游戏；鼠标控制瞄准，10 秒自动退出）：

```bat
run_overlay.bat --demo --seconds 10
```

快捷键：

| 按键 | 操作 |
| --- | --- |
| F8 | 显示/隐藏辅助层 |
| F9 | 清空台面和跟踪缓存，重新标定 |
| F10 | 鼠标方向 / 球杆视觉方向 |
| F11 | 球心、颜色、台面和袋口调试信息 |
| Ctrl+Shift+Q | 退出 |

系统托盘提供相同操作。为了避免与游戏内的取消操作冲突，Esc 不作为全局退出键。快捷键只监听，不阻断游戏原本的按键。

## 校准与离线分析

主要参数位于 `snooker_vision_overlay/config.yaml`。坐标和长度均为**客户区物理像素**，HSV 色相使用 OpenCV 的 0–179 范围。

- `vision.ball_radius_px` 是参考宽度下的球半径；`auto_scale_radius` 开启时按 `reference_table_width_px` 比例缩放。
- `vision.table_margin_px` 顺序是 **[上、下、左、右]**，正数收缩，负数扩张。
- `vision.table_rect` 可以手动指定 `[x, y, width, height]`；窗口尺寸变化后需重新校准该手动参数。
- 红色支持两组 HSV 区间，也支持色相下界大于上界的跨零范围。
- `physics.pocket_hit_tolerance_px` 表示袋口沿库边方向的半宽，是几何近似；需要结合真实游戏校准。

静态截图分析不需要启动覆盖层：

```bat
.venv\Scripts\python -m snooker_vision_overlay --image screenshot.png --cursor 650 300 --output out\analysis.png
```

输入应为游戏客户区截图。输出标注图片和同名 JSON，包括台面、球心、球色及轨迹；`--cursor` 是截图中的鼠标目标点。

校准器：

```bat
.venv\Scripts\python -m snooker_vision_overlay.calibrator screenshot.png --config snooker_vision_overlay\config.yaml --output snooker_vision_overlay\config.yaml
```

工具可调整球半径、缩放、四边边距和 HSV，观察检测结果并保存配置。先保存真实练习局面的客户区截图，校准球半径和台呢，再调整各球颜色。默认阈值是初始值，未针对你的游戏皮肤做实测标定。

## 验证工具

```bat
.venv\Scripts\python -m pytest snooker_vision_overlay\tests tests -q
.venv\Scripts\python -m snooker_vision_overlay.physics_demo --output out\overlay\physics_cases.png
.venv\Scripts\python -m snooker_vision_overlay.benchmark screenshot.png --frames 300
.venv\Scripts\python -m snooker_vision_overlay.benchmark screenshot.png --frames 300 --force-detection
.venv\Scripts\python -m snooker_vision_overlay.native_smoke
.venv\Scripts\python -m snooker_vision_overlay.live_smoke --seconds 10
.venv\Scripts\python -m snooker_vision_overlay.soak snooker_vision_overlay\examples\sample.png --config snooker_vision_overlay\examples\sample.yaml --seconds 1800
```

基准工具报告离线视觉与几何运算的平均值、P50、P95；不包含截屏、Qt 绘制和系统合成耗时。HUD 的毫秒数是工作线程本轮从窗口检查到几何计算的时间，也不等于显示器上最终可见的端到端延迟。

## 架构与关键修订

| 模块 | 责任 |
| --- | --- |
| `models.py` | 客户区物理坐标下的数据契约 |
| `config.py` | 默认值、严格参数校验、原子保存 |
| `dpi.py` | Qt 初始化前启用 Per-Monitor V2，旧系统降级校验 |
| `capture.py` | 窗口跟踪、DXGI 采集与 MSS 降级、多屏物理坐标 |
| `vision.py` | 台面、球体、粘连球、球色、球杆方向、运动与防抖 |
| `physics.py` | 假想球、首次碰撞、反弹、袋口、阻挡、分离线 |
| `overlay.py` | 无焦点、置顶、穿透、截图排除的 Qt 覆盖层 |
| `worker.py` | QThread 后台流水线与仅保留最新结果的交接槽 |
| `calibrator.py` | 离线识别、标注导出、Qt 校准界面 |

相对于原技术文档补充了以下处理：

1. **高 DPI**：Win32 放置覆盖层时使用物理像素，Qt 绘制时按实际 DPR 换算，支持负显示器坐标。跨屏、125% 和 150% 的真实误差仍需实机量测。
2. **截图反馈**：用 `WDA_EXCLUDEFROMCAPTURE` 排除覆盖层，并检查系统返回值。不支持截图排除时禁用实时覆盖层，避免辅助线进入视觉管线；演示模式不采集画面，可独立显示。
3. **帧有效期**：结果槽容量固定为一帧，过期结果隐藏；处理后再次检查窗口位置、大小、焦点，防止旧坐标错位。
4. **运动状态与白球**：使用逐球匹配和稳定帧数检测，运动期间默认暂停轨迹；台呢消失后立即停止显示识别结果。白球通过独立的低饱和球体轮廓与多方向圆边缘拟合定位，避免高光、暗边和贴近球杆使通用前景球心偏移；每帧必须有当前图像证据，白球消失时不沿用旧位置。运行状态面板分别显示白球是否识别、轨迹是否因运动暂停。
5. **球心与瞄准精度**：目标球先由距离图提名，再以局部颜色边界、抗锯齿梯度和分布在多个方向的圆弧拟合亚像素球心。仅在证据充分、位移合理时更新；不使用图像拟合半径直接替换游戏碰撞半径。默认防抖死区缩小到 0.35 px，平滑系数为 0.6。鼠标模式每个 GUI 刷新周期基于最新鼠标坐标重算几何，不必等下一张截图；画面有效期、窗口位置、运动暂停仍检查，鼠标更新不会让旧画面继续有效。
6. **几何事件**：考虑球半径不同、贴球、角点双轴反射、袋口开口、母球落袋风险和目标球路径阻挡。正碰不绘制虚假的母球分离线。
7. **静态画面复用**：只在完整输入画面逐像素一致、台面和半径也一致时复用上一帧检测。保留的是自有拷贝；任何像素变化都重新识别，鼠标方向和运动稳定计数每帧更新。`benchmark --force-detection` 可关闭该复用以测量真实检测成本。
7. **算法边界**：母球分离线是理想等质量无摩擦碰撞的切线基准；不预测旋转、摩擦、跟进、回旋、力度、袋角和复杂连锁碰撞。绿色进袋提示仅表示几何通路，不能保证实际进球。
8. **退出与恢复**：DXcam 的全局设备在主线程发现，工作线程显式管理 COM 生命周期，避免不支持 DXGI 时的原生退出崩溃。采集对象由工作线程创建和释放；设备故障自动退到 MSS，不重复使用旧截图。若采集驱动本身挂起，安全退出会等待驱动返回，而不会强制终止线程。

## 已执行的验证（2026-12-04）

- 完整新旧回归：184 项测试通过，另有 33 个子测试通过，无跳过。
- 校准合成场景：22 颗球全部识别，包括 15 颗紧贴红球；GUI 可提示无效 HSV，并在恢复参数后重新识别。
- 原生桌面覆盖层：在本机 125% 缩放下，物理窗口边界、穿透样式、命中测试、不抢焦点和截图排除均通过。
- 真实采集流水线：8 秒测试交付 273 个有效结果，每帧均识别 22 球；工作线程帧率中位数约 37.2 FPS，处理平均 26.8 ms、P95 29.3 ms，送达 GUI 平均约 30.2 ms。场景是置顶的静态合成窗口，包含一致帧检测复用；不代表持续变化的游戏画面或显示器最终端到端延迟。
- 本机 DXGI 返回设备接口不支持，已验证自动降级到 MSS 后可正常运行和退出。测试报告位于 `out/overlay/`。
- 60 秒离线静态图稳定性：2650 帧、约 44.2 FPS，RSS 增长约 0.28 MB、结束约 50.5 MB，整机 CPU 平均约 4.6%（6 个逻辑处理器）。该项不包含截屏或 Qt，且不能替代 30 分钟真实运行验收。

## 验收范围

自动化测试与合成图只能证明覆盖的数学、识别和生命周期行为。文档中的真实游戏精度 ≤1.5 px、红球外围识别 ≥95%、端到端 ≤30 ms、持续 ≥30 FPS、CPU <15% 和 30 分钟稳定性，必须用真实截图、显示器缩放和运行会话验收。不能从合成测试或离线基准推断这些指标已达成。
