"""Visible runtime diagnostics for states where no aiming overlay can be drawn."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


STATUS_TEXT = {
    "Waiting for game window": "等待游戏窗口：请进入球桌画面，并将游戏切到前台。",
    "Target missing, minimized, ambiguous or unfocused": "等待游戏窗口：请恢复游戏窗口并切到前台；引导线只在可见球桌上显示。",
    "No matching game window": "未找到匹配窗口：请打开球桌，或点击“指定窗口标题”。",
    "Target is minimized": "游戏窗口已最小化：请恢复窗口并切到前台。",
    "Multiple matching windows": "匹配到多个窗口：请将游戏切到前台，或指定更准确的窗口标题。",
    "Target is unfocused": "游戏未在前台：切回游戏后自动显示引导线。",
    "No table detected": "未识别到台面：请进入球桌画面；若已进入，需要校准台呢颜色或台面区域。",
    "No cue ball detected": "已识别台面，但未找到白球：需要校准球半径或白球颜色。",
    "No aim direction": "已识别白球：请移动鼠标确定方向，或按 F10 切换瞄准模式。",
    "Balls moving; waiting to settle": "球仍在运动，稳定后恢复引导线。",
    "No fresh capture": "未取得新截图：请确认窗口可见。",
    "Ready": "已就绪：请切回游戏查看；F8 显示/隐藏，F11 查看识别结果。",
    "Stopped": "已停止。",
}


class StatusWindow(QWidget):
    command = Signal(str)

    def __init__(self, config):
        super().__init__()
        self.setWindowTitle("Table Study — Status")
        self.resize(500, 245)
        self.settings = config["window"]
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.target = QLabel()
        self.target.setWordWrap(True)
        layout.addWidget(self.target)
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        instructions = QLabel("此面板只显示运行状态。游戏在前台、台面和白球识别成功后，引导线绘制在游戏上。关闭面板会继续在托盘运行。")
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        row = QHBoxLayout()
        for label, command in [("指定窗口标题", "target"), ("重新识别", "reset"),
                               ("显示/隐藏引导线", "toggle"), ("退出程序", "quit")]:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, cmd=command: self.command.emit(cmd))
            row.addWidget(button)
        layout.addLayout(row)
        self.update_state(None)

    def update_state(self, state, enabled=True, capture_excluded=True):
        status = state.status if state else "Waiting for game window"
        # Worker details retain the English prefix for logs and automated checks.
        if status.startswith("Target missing:"):
            status = status.split(":", 1)[1].strip()
        message = STATUS_TEXT.get(status, status)
        if not capture_excluded:
            message = "覆盖层截图排除失败，已禁用显示。请查看控制台错误。"
        elif not enabled:
            message = "引导线已关闭：按 F8 或点击“显示/隐藏引导线”恢复。\n" + message
        self.status.setText(message)
        target = self.settings["title"] or " / ".join(self.settings["title_keywords"])
        self.target.setText(f"匹配窗口标题：{target}")
        if state and state.vision:
            details = f"检测球数：{len(state.vision.balls)}　帧率：{state.fps:.0f} FPS　采集：{state.backend}"
            details += "\n白球：已识别" if state.vision.cue_ball else "\n白球：未识别"
            if state.vision.moving:
                details += "　轨迹因球体运动暂停"
            if state.solution and state.solution.cut_angle_deg is not None:
                details += f"\n切角：{state.solution.cut_angle_deg:.1f}°"
            if state.solution and state.solution.cue_scratch_hint:
                details += "　注意：母球有落袋风险"
            self.details.setText(details)
        else:
            self.details.setText("F8：显示/隐藏　F9：重新识别　Ctrl+Shift+Q：退出")
