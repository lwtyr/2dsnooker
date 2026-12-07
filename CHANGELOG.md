# 版本记录

## v1.1.0 · 2026-12-08

实时链路的"可观察面"改造。纯视觉的技术路线不变（仍不读内存、不注入、不 Hook 图形、
不合成输入），改动的是那些"不作为作弊仍然可被枚举"的特征：

- 热键改用 `GetAsyncKeyState` 边沿轮询（新增 `hotkeys.py`），移除 `pynput`。
  `pynput` 的 `GlobalHotKeys` 会安装系统级 `WH_KEYBOARD_LL` 钩子并常驻整个会话，
  从外部看与键盘记录器同类；轮询只做按键状态查询，不装钩子、不合成输入。
- 默认不再调用 `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)`。
  该标记可被任意进程用 `GetWindowDisplayAffinity` 读到，等于主动声明"此窗口不可录"。
  抓屏改走 GDI `BitBlt`（仅 `SRCCOPY`，不含 `CAPTUREBLT`），分层窗口天然不进画面；
  仅当回退到 MSS 时才按需启用排除标记（`overlay.enable_capture_exclusion()`）。
- 新增 `capture_backend: gdi` 并设为默认：`GetDC(None)` + 内存 DC，每线程复用
  DC/位图/缓冲，不占用 DXGI 桌面复制（`DuplicateOutput` 的独占失败本身可被探测）。
  `auto` 保留原来的 DXGI→MSS 顺序，`dxcam` / `mss` 仍可显式指定。
- `WindowTracker` 增加枚举缓存（`window_scan_interval_ms`，默认 500 ms）：
  逐帧不再做全量 `EnumWindows`，只保留一次前台查询与重标注；句柄失效时立即重扫。
- 悬浮层只在几何变化时 `SetWindowPos`，不再逐帧重定位。
- 名称与文案中性化：应用名、悬浮层标题、状态面板标题、托盘提示、启动脚本标题；
  运行状态面板默认不常驻显示（托盘提示承载状态，需要时再打开）。
- 依赖：`pynput` 移出 `requirements.txt` 与启动脚本的依赖探测。

配置新增：`window.window_scan_interval_ms`（0 = 逐帧，用于测试）、
`window.exclude_overlay_from_capture`（默认 true，`config.yaml` 设为 false 配合 GDI）。

回归：`pytest snooker_vision_overlay/tests/` → 222 passed（WSL 无 PySide6 时
overlay/status 用例按既有机制跳过）。

## v1.0.1 · 2026-12-06

- 修复换桌后窗口跟踪卡住的问题。新球桌切到前台时重新绑定窗口，作废旧帧和旧轨迹。F9 会重新查找游戏窗口并初始化识别。
- 减少连击文字产生的假黑球，以及偶发增减一个非白球候选导致的误暂停。保留对实际滚动和快速位移的暂停保护。
- 增加低对比绿球补检。常规检测漏掉绿球时，使用局部饱和度、球形轮廓及周围台呢验证候选。
- 增加窗口重建、短时采集丢失、手动重识别和视觉误检的回归测试。

## v1.0.0 · 初始版本

- 提供 Windows 纯视觉球桌识别、轨迹覆盖层、离线校准与启动脚本。
