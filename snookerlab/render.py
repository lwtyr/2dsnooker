"""渲染：调试图（PNG）、悬浮层图层（PIL RGBA）、ASCII 图。

三种输出对应三种用途：
* ``render_debug``：单帧离线排查（``--frame``），把识别结果画回原图；
* ``overlay_layer``：实时悬浮层用的透明图层（Windows 走分层窗口贴图）；
* ``ascii_map``：只有命令行时的"看图"手段——通过 SSH/远程桥调试时特别有用。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from . import geom
from .geom import Point
from .params import Params
from .planner import ShotPlan
from .rules import RulesState
from .table import TableModel
from .vision.balls import Detection
from .vision.surface import Surface
from .vision.track import SceneState

# BGR 绘制色
C_QUAD = (255, 210, 0)
C_POCKET = (255, 0, 220)
C_AIM = (0, 255, 255)
C_GHOST = (0, 200, 255)
C_TARGET = (0, 140, 255)
C_CONTACT = (255, 255, 255)
C_SAFETY = (140, 140, 140)
C_TEXT = (255, 255, 255)
C_OK = (120, 255, 120)
C_WARN = (80, 180, 255)
C_BAD = (90, 90, 255)

BALL_BGR: dict[str, tuple[int, int, int]] = {
    "红球": (44, 44, 205),
    "黄球": (30, 205, 245),
    "绿球": (46, 168, 52),
    "棕球": (38, 78, 132),
    "蓝球": (188, 96, 36),
    "粉球": (156, 140, 246),
    "黑球": (30, 30, 34),
    "白球": (236, 236, 238),
}


# --------------------------------------------------------------------------- #
# 调试图
# --------------------------------------------------------------------------- #
@dataclass
class RenderInput:
    """渲染所需的全部信息（都已经是"分析→原图"反缩放后的坐标）。"""

    surface: Surface | None
    detections: list[Detection]
    scene: SceneState | None
    plan: ShotPlan | None
    alternatives: list[ShotPlan]
    safety: Point | None
    model: TableModel | None
    rules: RulesState | None
    state: str
    note: str = ""


def render_debug(frame_bgr: np.ndarray, ri: RenderInput, params: Params, scale: float = 1.0) -> np.ndarray:
    """把识别结果画在原始帧上（scale = 原图/分析图）。"""
    img = frame_bgr.copy()

    def P(p: Point) -> tuple[int, int]:
        return (int(round(p[0] * scale)), int(round(p[1] * scale)))

    if ri.surface is not None:
        quad = [P(p) for p in ri.surface.quad]
        cv2.polylines(img, [np.array(quad, np.int32)], True, C_QUAD, 2, cv2.LINE_AA)
        for name, pos in ri.surface.pockets.items():
            cv2.circle(img, P(pos), max(int(4 * scale), 2), C_POCKET, 2, cv2.LINE_AA)
            cv2.putText(img, name, (P(pos)[0] + 4, P(pos)[1] - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * scale, C_POCKET, 1, cv2.LINE_AA)

    for d in ri.detections:
        c = P(d.pos)
        r = max(int(d.radius * scale), 2)
        cv2.circle(img, c, r, BALL_BGR.get(d.color, (255, 255, 255)), max(int(1 * scale), 1), cv2.LINE_AA)
        cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, max(int(3 * scale), 3), 1)

    if ri.model is not None and ri.plan is not None:
        plan = ri.plan
        node_px = [P(ri.model.transform.table_to_px(q)) for q in plan.cue_route]
        for a, b in zip(node_px, node_px[1:]):
            cv2.line(img, a, b, C_AIM, 1, cv2.LINE_AA)
        # 目标球 → 袋口
        t_px = P(ri.model.transform.table_to_px(plan.target.pos))
        pk_px = P(ri.model.transform.table_to_px(plan.pocket.center))
        cv2.line(img, t_px, pk_px, C_TARGET, 1, cv2.LINE_AA)
        ghost_px = P(ri.model.transform.table_to_px(plan.ghost))
        cv2.circle(img, ghost_px, max(int(ri.model.ball_radius_px() * scale * 0.95), 2), C_GHOST, 1, cv2.LINE_AA)
        contact_px = P(ri.model.transform.table_to_px(plan.contact))
        cv2.circle(img, contact_px, max(int(2 * scale), 2), C_CONTACT, -1, cv2.LINE_AA)
        cv2.circle(img, pk_px, max(int(6 * scale), 3), C_POCKET, 2, cv2.LINE_AA)
    elif ri.model is not None and ri.safety is not None:
        safe_px = P(ri.model.transform.table_to_px(ri.safety))
        if ri.scene is not None:
            cue = ri.scene.cue()
            if cue is not None:
                cv2.line(img, P(cue.pos), safe_px, C_SAFETY, 1, cv2.LINE_AA)
        cv2.circle(img, safe_px, max(int(4 * scale), 2), C_SAFETY, -1, cv2.LINE_AA)

    _put_text_block(img, _info_lines(ri), (10, 18), scale)
    return img


_ASCII_COLOR = {
    "红球": "red", "黄球": "yellow", "绿球": "green", "棕球": "brown",
    "蓝球": "blue", "粉球": "pink", "黑球": "black", "白球": "white",
}
_ASCII_PHASE = {
    "红球阶段": "reds", "红球后彩球": "color-after-red", "清彩阶段": "clearance",
}


def _plan_line(plan: ShotPlan) -> str:
    """ASCII 版路线描述：cv2 画不了中文，标注图上必须用英文。"""
    color = _ASCII_COLOR.get(plan.target.color, plan.target.color)
    extra = f" ({plan.cushions} rail)" if plan.cushions else ""
    return (
        f"{color} -> {plan.pocket.name}  cut={plan.cut_deg:.1f}deg"
        f"  power={plan.power:.0f}  chance={plan.chance * 100:.1f}%{extra}"
    )


def _info_lines(ri: RenderInput) -> list[str]:
    lines = [f"state={ri.state}"]
    if ri.note:
        lines.append(f"note: {ri.note}")
    if ri.rules is not None:
        lines.append(
            f"phase={_ASCII_PHASE.get(ri.rules.phase, ri.rules.phase)}"
            f" reds={ri.rules.reds_remaining}"
        )
        lines.append("legal=" + ",".join(_ASCII_COLOR.get(c, c) for c in ri.rules.legal_colors))
    if ri.surface is not None:
        lines.append(f"felt_hsv={ri.surface.felt_hsv} cov={ri.surface.coverage:.2f} blk={ri.surface.blocked_ratio:.2f}")
    if ri.scene is not None:
        lines.append(f"balls={len(ri.scene.confirmed())} motion={ri.scene.motion:.2f}")
    if ri.plan is not None:
        lines.append(_plan_line(ri.plan))
    for i, alt in enumerate(ri.alternatives[:2]):
        lines.append(f"alt{i + 1}: {_plan_line(alt)}")
    return lines


def _put_text_block(img: np.ndarray, lines: list[str], origin: tuple[int, int], scale: float) -> None:
    """ASCII 文本块（cv2 无法画中文，调试图统一用英文/数字）。"""
    x, y = origin
    fs = 0.42 * max(scale, 1.0)
    th = 1 if scale < 2 else 2
    line_h = int(15 * max(scale, 1.0))
    for i, line in enumerate(lines):
        ypos = y + i * line_h
        (tw, tbuf), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(img, (x - 3, ypos - line_h + 4), (x + tw + 3, ypos + 4), (0, 0, 0), -1)
        cv2.putText(img, line, (x, ypos), cv2.FONT_HERSHEY_SIMPLEX, fs, C_TEXT, th, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# 悬浮层图层
# --------------------------------------------------------------------------- #
_ZH = {
    "reds": "打红球",
    "color": "打彩球",
    "clearance": "清彩",
    "ready": "出线",
    "moving": "球在动",
    "settling": "稳定中",
    "blocked": "遮挡/看不清",
    "no_plan": "无可行路线",
    "safety": "防守提示",
}

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyh.ttf",
    r"C:\Windows\Fonts\simhei.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
]


def load_font(size: int):
    """尝试加载中文字体；失败返回 None（调用方退回 ASCII 文本）。"""
    try:
        from PIL import ImageFont
    except Exception:  # pragma: no cover
        return None
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return None


def overlay_layer(
    size: tuple[int, int],
    ri: RenderInput,
    params: Params,
    scale: float = 1.0,
) -> "np.ndarray":
    """生成悬浮层 RGBA（numpy 数组，用于分层窗口）。"""
    from PIL import Image, ImageDraw

    rp = params.render
    w, h = size
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    font = load_font(rp.font_size)
    font_small = load_font(max(rp.font_size - 2, 10))

    def P(p: Point) -> tuple[float, float]:
        # 分析坐标 → 图层像素（图层尺寸 = 捕获区域尺寸，scale = 原图/分析图）
        return (p[0] * scale, p[1] * scale)

    # 台面轮廓
    if ri.surface is not None:
        quad = [P(p) for p in ri.surface.quad]
        dr.line(quad + [quad[0]], fill=(0, 210, 255, 120), width=1)

    # 路线
    if ri.model is not None and ri.plan is not None:
        plan = ri.plan
        nodes = [P(ri.model.transform.table_to_px(q)) for q in plan.cue_route]
        for a, b in zip(nodes, nodes[1:]):
            dr.line([a, b], fill=rp.color_route if len(nodes) > 2 else rp.color_aim, width=rp.line_width)
        ghost = P(ri.model.transform.table_to_px(plan.ghost))
        gr = max(ri.model.ball_radius_px() * scale * 0.95, 3.0)
        dr.ellipse([ghost[0] - gr, ghost[1] - gr, ghost[0] + gr, ghost[1] + gr],
                   outline=rp.color_aim, width=rp.line_width)
        tgt = P(ri.model.transform.table_to_px(plan.target.pos))
        tr = max(ri.model.ball_radius_px() * scale * 1.25, 4.0)
        dr.ellipse([tgt[0] - tr, tgt[1] - tr, tgt[0] + tr, tgt[1] + tr],
                   outline=rp.color_target, width=rp.line_width)
        pk = P(ri.model.transform.table_to_px(plan.pocket.center))
        pr = max(ri.model.ball_radius_px() * scale * 1.6, 6.0)
        dr.ellipse([pk[0] - pr, pk[1] - pr, pk[0] + pr, pk[1] + pr],
                   outline=rp.color_pocket, width=rp.line_width)
        if rp.show_contact_point:
            cp = P(ri.model.transform.table_to_px(plan.contact))
            dr.line([cp[0] - 4, cp[1], cp[0] + 4, cp[1]], fill=(255, 255, 255, 220), width=1)
            dr.line([cp[0], cp[1] - 4, cp[0], cp[1] + 4], fill=(255, 255, 255, 220), width=1)
    elif ri.model is not None and ri.safety is not None:
        if ri.scene is not None and ri.scene.cue() is not None:
            cue = ri.scene.cue()
            assert cue is not None
            dr.line([P(cue.pos), P(ri.model.transform.table_to_px(ri.safety))],
                    fill=(150, 150, 150, 160), width=1)

    # 文字面板
    lines = _panel_lines(ri)
    if lines:
        pad = 6
        x, y = rp.info_anchor
        text_w = 0
        for line in lines:
            if font is not None:
                tw = dr.textlength(line, font=font if line is lines[0] else font_small)
            else:
                tw = 8 * len(line)
            text_w = max(text_w, int(tw))
        line_h = rp.font_size + 6
        box = [x - pad, y - pad, x + text_w + pad, y + line_h * len(lines) + pad]
        dr.rectangle(box, fill=rp.color_text_bg)
        for i, line in enumerate(lines):
            f = font if i == 0 else font_small
            if f is not None:
                dr.text((x, y + i * line_h), line, font=f, fill=rp.color_text)
            else:
                dr.text((x, y + i * line_h), _ascii_only(line), fill=rp.color_text)
    return np.asarray(img)


def _ascii_only(text: str) -> str:
    return text.encode("ascii", "ignore").decode("ascii") or "-"


def _panel_lines(ri: RenderInput) -> list[str]:
    lines: list[str] = []
    if ri.state == "ready" and ri.plan is not None:
        plan = ri.plan
        extra = f" {plan.cushions}库" if plan.cushions else ""
        lines.append(f"{plan.target.color} → {plan.pocket.name}{extra}")
        lines.append(f"切角 {plan.cut_deg:.0f}° · 力度 {plan.power:.0f} · 成功 {plan.chance * 100:.0f}%")
    elif ri.state == "ready" and ri.safety is not None:
        lines.append("无进球路线：防守提示")
    else:
        lines.append(_ZH.get(ri.state, ri.state))
        if ri.note:
            lines.append(ri.note)
    if ri.rules is not None:
        lines.append(f"{ri.rules.phase} · 红球 {ri.rules.reds_remaining} · 目标 {'/'.join(ri.rules.legal_colors)}")
    if ri.alternatives and ri.plan is not None:
        alts = " | ".join(f"{a.target.color}→{a.pocket.name} {a.chance * 100:.0f}%" for a in ri.alternatives[:2])
        lines.append(f"备选 {alts}")
    return lines


# --------------------------------------------------------------------------- #
# ASCII 图（远程排查用）
# --------------------------------------------------------------------------- #
_ASCII_COLORS = {
    "红球": "R",
    "黄球": "Y",
    "绿球": "g",
    "棕球": "n",
    "蓝球": "B",
    "粉球": "P",
    "黑球": "K",
    "白球": "W",
}


def ascii_map(
    model: TableModel | None,
    scene: SceneState | None,
    ri: RenderInput | None = None,
    width: int = 108,
) -> str:
    """把台面画成字符网格：x 向右（长边）、y 向下（短边）。"""
    if model is None:
        return "(no table model)"
    L, W = model.length, model.width
    aspect = W / L
    cols = max(int(width), 30)
    rows = max(int(cols * aspect), 8)
    grid = [[" " for _ in range(cols)] for _ in range(rows)]

    def cell(p: Point) -> tuple[int, int]:
        cx = int(round(p[0] / L * (cols - 1)))
        ry = int(round(p[1] / W * (rows - 1)))
        return max(0, min(cols - 1, cx)), max(0, min(rows - 1, ry))

    # 边框
    for c in range(cols):
        grid[0][c] = "-"
        grid[rows - 1][c] = "-"
    for r in range(rows):
        grid[r][0] = "|"
        grid[r][cols - 1] = "|"
    for name, pocket in model.pockets.items():
        cx, cy = cell(pocket.center)
        grid[cy][cx] = "O"

    # 球
    balls = scene.confirmed() if scene is not None else []
    for b in balls:
        p_mm = model.transform.px_to_table(b.pos)
        cx, cy = cell(p_mm)
        grid[cy][cx] = _ASCII_COLORS.get(b.color, "?")

    # 路线 / 目标
    if ri is not None and ri.plan is not None:
        for q in ri.plan.cue_route:
            cx, cy = cell(q)
            if grid[cy][cx] == " ":
                grid[cy][cx] = "."
        cx, cy = cell(ri.plan.ghost)
        if grid[cy][cx] == " ":
            grid[cy][cx] = "+"
        cx, cy = cell(ri.plan.pocket.center)
        grid[cy][cx] = "@"

    lines = ["+" + "-" * (cols - 2) + "+"]
    lines += ["|" + "".join(row[1:-1]) + "|" for row in grid[1 : rows - 1]]
    lines.append("+" + "-" * (cols - 2) + "+")
    legend = "R红 Y黄 g绿 n棕 B蓝 P粉 K黑 W白 O袋 @目标球 +鬼球 .母球路线"
    return "\n".join(lines) + "\n" + legend


def plan_summary(ri: RenderInput) -> dict:
    """紧凑的 JSON 结果（远程桥输出必须短，所以只放必要字段）。"""
    out: dict = {"state": ri.state}
    if ri.note:
        out["note"] = ri.note
    if ri.rules is not None:
        out["phase"] = ri.rules.phase
        out["reds"] = ri.rules.reds_remaining
        out["legal"] = ri.rules.legal_colors
    if ri.scene is not None:
        out["balls"] = len(ri.scene.confirmed())
        out["counts"] = ri.scene.counts()
        out["motion"] = round(ri.scene.motion, 2)
    if ri.surface is not None:
        out["coverage"] = round(ri.surface.coverage, 3)
        out["blocked"] = round(ri.surface.blocked_ratio, 3)
        out["felt"] = list(ri.surface.felt_hsv)
        if ri.surface.quality_note:
            out["surface_note"] = ri.surface.quality_note
    if ri.plan is not None:
        p = ri.plan
        out["plan"] = {
            "target": p.target_color,
            "pocket": p.pocket.name,
            "cushions": p.cushions,
            "cut_deg": round(p.cut_deg, 1),
            "power": round(p.power, 0),
            "chance": round(p.chance, 3),
            "cue_travel_mm": round(p.cue_travel, 1),
            "object_travel_mm": round(p.object_travel, 1),
        }
    if ri.alternatives:
        out["alternatives"] = [
            {"target": a.target_color, "pocket": a.pocket.name, "chance": round(a.chance, 3)}
            for a in ri.alternatives[:2]
        ]
    if ri.safety is not None and ri.plan is None:
        out["safety"] = [round(ri.safety[0], 1), round(ri.safety[1], 1)]
    return out
