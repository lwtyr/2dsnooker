"""斯诺克规则层：阶段判定、合法目标、清彩顺序、跨帧滞回。

只做"该打什么"的判定，不做"能不能打进"（那是 planner 的事）。规则层拿到的输入是
**已经过跨帧确认**的各颜色球数，因此它必须自己处理两件现实问题：

1. 检出的球数会抖动（瞬时漏检/重复），不能直接当成"落袋"；
2. 玩家可能手动指定目标（例如最后一颗红球后想提前打别的彩球）。

于是这里实现两个机制：
* **滞回**：某颜色连续缺失 ``potted_frames`` 帧才算落袋；重新出现连续
  ``return_frames`` 帧才算回到台面（用于误检恢复）。
* **人工覆盖**：``override`` 由按键设定，母球发生明显位移（= 打了一杆）后自动失效。
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLEARANCE_ORDER = ["黄球", "绿球", "棕球", "蓝球", "粉球", "黑球"]
COLOR_VALUES = {"红球": 1, "黄球": 2, "绿球": 3, "棕球": 4, "蓝球": 5, "粉球": 6, "黑球": 7}
ALL_COLORS = ["黄球", "绿球", "棕球", "蓝球", "粉球", "黑球"]

PHASE_REDS = "红球阶段"
PHASE_COLOR_AFTER_RED = "红球后彩球"
PHASE_CLEARANCE = "清彩阶段"


@dataclass
class RulesState:
    """对外发布的规则状态。"""

    phase: str
    reds_remaining: int
    legal_colors: list[str]          # 合法目标颜色（本杆可打）
    suggested_color: str | None      # 规则层建议的优先颜色
    potted: dict[str, int]           # 已确认落袋数量
    note: str = ""
    override: str | None = None      # 人工覆盖："reds" / "color"

    def summary(self) -> str:
        legal = "/".join(self.legal_colors) if self.legal_colors else "无"
        return f"{self.phase} · 红{self.reds_remaining} · 打{legal}"


@dataclass
class _ColorTrack:
    """单颜色的存在性滞回状态。"""

    present_frames: int = 0
    missing_frames: int = 0
    confirmed_absent: bool = False


@dataclass
class Referee:
    """斯诺克裁判（目标选择状态机）。"""

    potted_frames: int = 4
    return_frames: int = 3
    _tracks: dict[str, _ColorTrack] = field(default_factory=dict)
    _after_red: bool = False
    _reds_potted: int = 0
    _override: str | None = None
    _override_cue_pos: tuple[float, float] | None = None
    _override_reset_dist: float = 0.0
    _last_counts: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # 更新入口
    # ------------------------------------------------------------------ #
    def update(self, counts: dict[str, int]) -> RulesState:
        """喂入当前（已确认的）各颜色球数，返回规则状态。"""
        counts = dict(counts)
        reds_present = int(counts.get("红球", 0))

        # 1) 单颜色滞回：确认"落袋" / "回到台面"
        for color in ["红球", *ALL_COLORS]:
            track = self._tracks.setdefault(color, _ColorTrack())
            seen = int(counts.get(color, 0)) > 0
            if seen:
                track.present_frames += 1
                track.missing_frames = 0
                if track.confirmed_absent and track.present_frames >= self.return_frames:
                    track.confirmed_absent = False
            else:
                track.missing_frames += 1
                track.present_frames = 0
                if not track.confirmed_absent and track.missing_frames >= self.potted_frames:
                    track.confirmed_absent = True

        # 2) 红球数量下降 → 进入"打彩球"；彩球落袋 → 回到红球（仍有红球时）
        prev_reds = self._last_counts.get("红球", reds_present)
        if reds_present < prev_reds:
            self._reds_potted += prev_reds - reds_present
            self._after_red = True
        if self._after_red:
            for color in ALL_COLORS:
                prev = self._last_counts.get(color, 0)
                now = int(counts.get(color, 0))
                if now < prev:
                    self._after_red = False
                    break
        self._last_counts = counts

        potted = {
            color: (1 - int(counts.get(color, 0) > 0)) if color != "红球" else 0
            for color in ALL_COLORS
        }
        potted["红球"] = max(0, self._reds_potted)

        # 3) 阶段判定
        if reds_present > 0:
            phase = PHASE_COLOR_AFTER_RED if self._after_red else PHASE_REDS
        else:
            any_color = any(int(counts.get(c, 0)) > 0 for c in ALL_COLORS)
            phase = PHASE_COLOR_AFTER_RED if (self._after_red and any_color) else PHASE_CLEARANCE

        # 4) 合法目标。注意判据是"未被确认落袋"而不是"本帧检出"：
        #    瞬时漏检由滞回吸收，不能立刻把目标切到下一颗彩球。
        present_colors = [c for c in CLEARANCE_ORDER if not self._tracks[c].confirmed_absent]
        if phase == PHASE_REDS:
            legal = ["红球"]
        elif phase == PHASE_COLOR_AFTER_RED:
            legal = list(ALL_COLORS) if not present_colors else present_colors
        else:
            legal = present_colors[:1]

        # 5) 人工覆盖
        if self._override == "color" and phase == PHASE_REDS:
            legal = list(ALL_COLORS) if not present_colors else present_colors
            phase = PHASE_COLOR_AFTER_RED
        elif self._override == "reds" and reds_present > 0:
            legal = ["红球"]
            phase = PHASE_REDS

        suggested = max(legal, key=lambda c: COLOR_VALUES.get(c, 0)) if legal else None
        note = self._note(phase, counts, present_colors)

        return RulesState(
            phase=phase,
            reds_remaining=reds_present,
            legal_colors=legal,
            suggested_color=suggested,
            potted=potted,
            note=note,
            override=self._override,
        )

    # ------------------------------------------------------------------ #
    # 人工覆盖
    # ------------------------------------------------------------------ #
    def set_override(self, override: str | None, cue_pos: tuple[float, float] | None = None,
                     reset_dist: float = 0.0) -> None:
        """设定人工目标（"reds" / "color" / None 清除）。"""
        self._override = override
        self._override_cue_pos = cue_pos
        self._override_reset_dist = reset_dist

    def note_cue_move(self, cue_pos: tuple[float, float] | None) -> None:
        """母球位移超过阈值 → 认为打了一杆，人工覆盖自动失效（避免状态泄漏）。"""
        if self._override is None or cue_pos is None or self._override_cue_pos is None:
            return
        dx = cue_pos[0] - self._override_cue_pos[0]
        dy = cue_pos[1] - self._override_cue_pos[1]
        if (dx * dx + dy * dy) ** 0.5 >= self._override_reset_dist > 0:
            self._override = None
            self._override_cue_pos = None

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """回到开球状态（新一局）。"""
        self._tracks.clear()
        self._after_red = False
        self._reds_potted = 0
        self._override = None
        self._override_cue_pos = None
        self._last_counts = {}

    # ------------------------------------------------------------------ #
    def _note(self, phase: str, counts: dict[str, int], present_colors: list[str]) -> str:
        if phase == PHASE_REDS:
            return "打红球：选成功率最高的红球"
        if phase == PHASE_COLOR_AFTER_RED:
            if self._override == "color":
                return "人工指定：本杆打彩球"
            return "红球已进：本杆打彩球（可挑高分）"
        if not present_colors:
            return "清彩结束"
        return f"清彩：按序打 {present_colors[0]}"

    # ------------------------------------------------------------------ #
    def remaining_summary(self) -> str:
        """用于界面显示的剩余球摘要。"""
        parts = []
        for color in ["红球", *CLEARANCE_ORDER]:
            track = self._tracks.get(color)
            if track is None:
                continue
            tag = "✔" if track.confirmed_absent else "·"
            parts.append(f"{color[:1]}{tag}")
        return " ".join(parts)
