"""参数配置：嵌套数据类 + JSON 持久化。

设计取舍
--------
* 所有可调参数集中在此，视觉/规划/渲染模块只读取 `Params`，不各自藏魔法数。
* 载入时**忽略未知键、缺失键取默认值**，因此新增参数不会让旧配置文件失效；
  但写入时做一次类型校验（`_coerce`），避免手改 JSON 把 float 写成字符串后
  静默出错。
* 配置文件默认放在 ``~/.snookerlab/config.json``，与其它项目互不干扰。
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".snookerlab" / "config.json"


# --------------------------------------------------------------------------- #
# 台面物理参数（斯诺克标准：11ft 10in 台面，球径 52.5mm）
# --------------------------------------------------------------------------- #
@dataclass
class TableParams:
    """台面几何参数（单位：毫米，与真实斯诺克一致）。"""

    play_length: float = 3569.0  # 击球区长边（标准 11ft 10in）
    play_width: float = 1778.0   # 击球区短边（标准 5ft 10in）
    ball_diameter: float = 52.5  # 球径
    corner_aperture: float = 89.0   # 角袋开口宽
    middle_aperture: float = 86.0   # 中袋开口宽
    corner_depth_ratio: float = 0.50  # 角袋瞄准点沿对角线的进深（×开口宽）
    middle_depth_ratio: float = 0.32  # 中袋瞄准点沿法线的进深（×开口宽）
    corner_accept_deg: float = 78.0   # 角袋可接受入射角半窗（相对进袋方向）
    middle_accept_deg: float = 42.0   # 中袋可接受入射角半窗
    baulk_line: float = 736.6         # 开球线距底库距离
    d_radius: float = 292.0           # 半圆区半径
    black_spot_from_top: float = 324.0  # 黑球点到顶库距离
    baulk_at_left: bool = True        # 图像中开球区在左侧（仅影响点位与提示）


# --------------------------------------------------------------------------- #
# 视觉参数
# --------------------------------------------------------------------------- #
@dataclass
class VisionParams:
    """视觉阈值。经验值来自对真实游戏截图的采样，改动后请跑 `tools/probe_colors.py` 复核。"""

    analysis_width: int = 960        # 分析用缩放宽度（越大越准、越慢）
    blur_ksize: int = 3
    felt_hue_window: int = 14        # 台呢色调容差（HSV 的 H，OpenCV 0~179）
    felt_sat_window: int = 70        # 台呢饱和度容差
    felt_val_window: int = 60        # 台呢明度容差
    felt_min_sat: int = 40           # 台呢最小饱和度（低于此值不算台呢）
    min_surface_coverage: float = 0.55   # 台面掩膜占四边形面积下限，低于则判"看不清"
    edge_scan_px: int = 26           # 台面边缘亚像素扫描范围（分析分辨率）
    edge_scan_steps: int = 52        # 每条边的法线采样点
    ball_min_area_ratio: float = 0.32    # 单球面积下限（× 期望球面积）
    ball_max_area_ratio: float = 1.75    # 单球面积上限
    cluster_min_area_ratio: float = 1.75  # 粘连簇判定下限
    ball_edge_rays: int = 24         # 亚像素边缘拟合的射线数
    ball_radius_tol: float = (0.62, 1.42)  # 检出半径/期望半径 允许区间
    ball_min_circularity: float = 0.55
    max_balls_per_color: dict[str, int] = field(default_factory=lambda: {
        "红球": 15, "黄球": 1, "绿球": 1, "棕球": 1, "蓝球": 1, "粉球": 1, "黑球": 1, "白球": 1,
    })
    rim_dark_suppress: float = 0.55  # 球面暗部与黑球的区分阈值（相对于台呢明度）
    occlusion_block_ratio: float = 0.28  # 四边形内"既非台呢也非球"的比例超过此值 → 判遮挡
    surface_ema_alpha: float = 0.30      # 台面锁定 EMA 系数
    surface_move_tolerance: float = 0.012  # 台面四角位移超过（× 画面对角线）视为窗口移动
    surface_accept_after: int = 8        # 连续多少帧大跳变后才接受新台面
    pack_residual_ball: bool = True     # 挖掉晶格球盘后，把粘在球堆上的彩球也收进来
    pack_debug: bool = False            # 打印球堆晶格拟合的中间结果
    pack_fit_blob_min: float = 0.80    # 晶格拟合：格点处的球堆覆盖率下限
    pack_fit_red_min: float = 0.60     # 晶格拟合：格点处的红球掩膜覆盖率下限（挡粉球）
    pocket_debris_reach: float = 1.6   # 袋口碎片判定：到袋口排除盘半径的倍数
    pocket_debris_area: float = 1.4    # 超过该倍球面积才判为袋口碎片
    subpixel_refine: bool = True
    use_physical_ball_radius: bool = False  # 期望球半径优先用物理换算（默认用实测中位数）


@dataclass
class TrackerParams:
    """跨帧跟踪与稳定输出。"""

    gate_ratio: float = 0.95         # 关联半径（× 球径）
    confirm_frames: int = 2          # 连续命中多少帧才对外发布
    max_misses: int = 5              # 连续丢失多少帧后撤销
    smooth_window: int = 3           # 位置中位数平滑窗口
    motion_ratio: float = 0.22       # 位移超过（× 球半径）视为"运动中"
    settle_frames: int = 3           # 连续多少帧稳定才发布瞄准线
    potted_frames: int = 4           # 持续缺失多少帧才认为已落袋（规则层用）


# --------------------------------------------------------------------------- #
# 规划参数
# --------------------------------------------------------------------------- #
@dataclass
class PlannerParams:
    """进球路线规划与成功率启发式。"""

    max_cushions: int = 2            # 最多容许几库
    cushion_penalty: float = 0.16    # 每库对容错的惩罚系数
    aim_noise_deg: float = 0.42      # 假设的瞄准噪声 σ（度），随距离略增
    aim_noise_per_1000mm_deg: float = 0.05
    cut_penalty: float = 0.30        # 大角度切球的附加惩罚（× (1-cosθ)）
    pocket_mouth_margin: float = 8.0  # 库边解围时，反弹点离袋口至少要留的距离
    rail_inset_ratio: float = 0.999  # 反弹点相对边库的收缩比例
    min_chance: float = 0.03         # 低于此成功率不显示为进球路线
    prefer_color_value: bool = True  # 红球阶段打彩球时倾向高分彩球
    power_min: float = 6.0           # 力度显示下限（1~100）
    power_max: float = 96.0
    max_targets_examined: int = 40   # 每帧最多评估的目标球数（性能保险）


# --------------------------------------------------------------------------- #
# 渲染 / 交互参数
# --------------------------------------------------------------------------- #
@dataclass
class RenderParams:
    """悬浮层与调试图的绘制参数。"""

    line_width: int = 2
    ghost_radius_scale: float = 1.0
    color_aim: tuple[int, int, int, int] = (0, 255, 255, 235)      # RGBA
    color_route: tuple[int, int, int, int] = (0, 190, 255, 190)
    color_target: tuple[int, int, int, int] = (255, 120, 0, 235)
    color_pocket: tuple[int, int, int, int] = (255, 0, 200, 220)
    color_text: tuple[int, int, int, int] = (255, 255, 255, 240)
    color_text_bg: tuple[int, int, int, int] = (0, 0, 0, 150)
    show_ghost: bool = True
    show_route: bool = True
    show_contact_point: bool = True
    font_size: int = 14
    draw_debug_balls: bool = False     # 在悬浮层上叠加检出球圈的调试图层
    info_anchor: tuple[int, int] = (12, 12)


# --------------------------------------------------------------------------- #
# 运行参数
# --------------------------------------------------------------------------- #
@dataclass
class RuntimeParams:
    """运行期行为。"""

    fps: float = 30.0                # 目标分析帧率
    region: tuple[int, int, int, int] | None = None  # 捕获区域 x,y,w,h
    click_through: bool = True       # 启动时鼠标穿透
    hidden: bool = False             # 启动时隐藏悬浮层
    debug_dir: str | None = None     # 非空则定期写出标注图
    debug_every: int = 0             # 每 N 帧写一次调试图（0=不写）
    log_every: float = 5.0           # 秒：性能摘要输出间隔
    headless: bool = False           # 强制无界面（CI / 纯离线）


@dataclass
class Params:
    """根配置。"""

    table: TableParams = field(default_factory=TableParams)
    vision: VisionParams = field(default_factory=VisionParams)
    tracker: TrackerParams = field(default_factory=TrackerParams)
    planner: PlannerParams = field(default_factory=PlannerParams)
    render: RenderParams = field(default_factory=RenderParams)
    runtime: RuntimeParams = field(default_factory=RuntimeParams)

    # ------------------------------------------------------------------ #
    # 序列化
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Params":
        """宽松载入：忽略未知键，缺失键取默认值。"""
        root = cls()
        if not isinstance(data, dict):
            return root
        for section in dataclasses.fields(cls):
            if section.name not in data or not isinstance(data[section.name], dict):
                continue
            target = getattr(root, section.name)
            if not dataclasses.is_dataclass(target):
                continue
            for f in dataclasses.fields(target):
                if f.name not in data[section.name]:
                    continue
                raw = data[section.name][f.name]
                coerced = _coerce(raw, getattr(target, f.name))
                if coerced is not None:
                    setattr(target, f.name, coerced)
        root.validate()
        return root

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Params":
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        try:
            with open(p, "r", encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh))
        except (OSError, json.JSONDecodeError, ValueError):
            return cls()

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        tmp.replace(p)
        return p

    # ------------------------------------------------------------------ #
    # 一致性校验
    # ------------------------------------------------------------------ #
    def validate(self) -> None:
        """把越界参数夹回合理区间，而不是抛异常（保证线上不会因手改配置崩溃）。"""
        v, t, pl, rt = self.vision, self.tracker, self.planner, self.runtime
        v.analysis_width = int(_clamp(v.analysis_width, 320, 3840))
        v.blur_ksize = int(_clamp(v.blur_ksize, 0, 15))
        pl.max_cushions = int(_clamp(pl.max_cushions, 0, 2))
        pl.min_chance = float(_clamp(pl.min_chance, 0.0, 1.0))
        t.confirm_frames = int(_clamp(t.confirm_frames, 1, 20))
        t.max_misses = int(_clamp(t.max_misses, 1, 60))
        t.potted_frames = int(_clamp(t.potted_frames, 2, 60))
        rt.fps = float(_clamp(rt.fps, 1.0, 240.0))
        self.table.ball_diameter = float(_clamp(self.table.ball_diameter, 10.0, 200.0))
        self.table.play_length = float(_clamp(self.table.play_length, 500.0, 20000.0))
        self.table.play_width = float(_clamp(self.table.play_width, 250.0, 10000.0))

    def ball_radius_mm(self) -> float:
        return self.table.ball_diameter / 2.0


def _clamp(value: Any, lo: float, hi: float) -> float:
    try:
        return min(max(float(value), lo), hi)
    except (TypeError, ValueError):
        return lo


def _coerce(raw: Any, default: Any) -> Any | None:
    """按默认值的类型解释 raw；解释不了就返回 None（保留默认）。"""
    if raw is None:
        return None
    if isinstance(default, bool):
        return bool(raw)
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None
    if isinstance(default, float):
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
    if isinstance(default, str):
        return str(raw)
    if isinstance(default, tuple) and default is not None:
        if isinstance(raw, (list, tuple)) and len(raw) == len(default):
            try:
                if all(isinstance(x, int) for x in default):
                    return tuple(int(x) for x in raw)
                return tuple(float(x) for x in raw)
            except (TypeError, ValueError):
                return None
        if default == () and isinstance(raw, (list, tuple)):
            return tuple(raw)
        return None
    if isinstance(default, dict):
        return dict(raw) if isinstance(raw, dict) else None
    return None
