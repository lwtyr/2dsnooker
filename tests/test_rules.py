"""斯诺克规则层测试：阶段、清彩顺序、滞回、人工覆盖。"""

from __future__ import annotations

from snookerlab.rules import (
    PHASE_CLEARANCE,
    PHASE_COLOR_AFTER_RED,
    PHASE_REDS,
    Referee,
)


def _counts(reds: int, **colors: int) -> dict[str, int]:
    base = {c: 0 for c in ["黄球", "绿球", "棕球", "蓝球", "粉球", "黑球"]}
    base.update(colors)
    base["红球"] = reds
    return base


def test_initial_phase_is_reds():
    ref = Referee()
    st = ref.update(_counts(15, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.phase == PHASE_REDS
    assert st.legal_colors == ["红球"]
    assert st.reds_remaining == 15


def test_after_red_pot_goes_for_color():
    ref = Referee()
    full = _counts(15, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1)
    ref.update(full)
    st = ref.update(_counts(14, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.phase == PHASE_COLOR_AFTER_RED
    assert "黑球" in st.legal_colors
    assert st.suggested_color == "黑球"


def test_color_pot_returns_to_reds():
    ref = Referee()
    ref.update(_counts(15, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    ref.update(_counts(14, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    st = ref.update(_counts(14, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=0, 黑球=1))  # 粉球进了
    assert st.phase == PHASE_REDS
    assert st.legal_colors == ["红球"]


def test_clearance_order_strict():
    ref = Referee()
    st = ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.phase == PHASE_CLEARANCE
    assert st.legal_colors == ["黄球"]
    # 黄球连续缺失 → 轮到绿球
    for _ in range(ref.potted_frames):
        st = ref.update(_counts(0, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.legal_colors == ["绿球"]
    st = ref.update(_counts(0, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    for _ in range(ref.potted_frames):
        st = ref.update(_counts(0, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.legal_colors == ["棕球"]


def test_hysteresis_single_frame_miss_is_ignored():
    ref = Referee()
    ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    st = ref.update(_counts(0, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))  # 黄球漏检一帧
    assert st.legal_colors == ["黄球"]
    # 黄球回来了
    st = ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.legal_colors == ["黄球"]


def test_last_red_then_colors():
    """最后一颗红球进袋后：先打一颗任选彩球，随后严格清彩。"""
    ref = Referee()
    ref.update(_counts(1, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    st = ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.phase == PHASE_COLOR_AFTER_RED
    st = ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=0, 黑球=1))
    assert st.phase == PHASE_CLEARANCE
    assert st.legal_colors == ["黄球"]


def test_override_color_then_auto_reset():
    ref = Referee()
    ref.update(_counts(5, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    ref.set_override("color", cue_pos=(1000.0, 500.0), reset_dist=60.0)
    st = ref.update(_counts(5, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.phase == PHASE_COLOR_AFTER_RED
    assert "黑球" in st.legal_colors
    # 母球没怎么动 → 覆盖保持
    ref.note_cue_move((1010.0, 505.0))
    st = ref.update(_counts(5, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.override == "color"
    # 母球大幅位移 → 打了一杆，覆盖失效
    ref.note_cue_move((1200.0, 700.0))
    st = ref.update(_counts(5, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.override is None
    assert st.phase == PHASE_REDS


def test_override_reds_in_clearance_has_no_effect():
    ref = Referee()
    ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    ref.set_override("reds", cue_pos=(100.0, 100.0), reset_dist=60.0)
    st = ref.update(_counts(0, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    # 台面上没有红球，不能覆盖出红球目标
    assert st.legal_colors == ["黄球"]


def test_reset_returns_to_break():
    ref = Referee()
    ref.update(_counts(15, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    ref.update(_counts(14, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    ref.reset()
    st = ref.update(_counts(15, 黄球=1, 绿球=1, 棕球=1, 蓝球=1, 粉球=1, 黑球=1))
    assert st.phase == PHASE_REDS
    assert st.potted["红球"] == 0
