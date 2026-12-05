# tools/

放一次性脚本（对齐参考项目的 `tools/`）：

- `sweep_scale.py`  —— 合成场景多分辨率扫描，输出"命中数 / 圆心误差 / 耗时"表格
- `dump_mask.py`    —— 把球掩膜叠加到帧上存 PNG，肉眼排查掩膜问题
- `bench_frame.py`  —— 对目录里的真实截图跑批量统计（配合 `main.py --batch`）

真实截图回归集建议放 `reference_frames/`。
