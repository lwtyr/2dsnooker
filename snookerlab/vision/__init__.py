"""视觉层：从截屏像素恢复台面、袋口与球位。

数据流
------
``帧(BGR) → 台呢色估计 → 台面四边形/袋口(surface) → 球检测(balls) → 跨帧跟踪(track)``

与几何/规则层不同，这一层的输出必须带**置信度**：它会如实报告"看不清"，
让上层决定是否停止出线，而不是硬猜球位。
"""

from .balls import Detection, detect_balls
from .colors import FELT_FALLBACK, classify_hsv, estimate_felt, felt_distance, hsv_distance
from .surface import Surface, SurfaceTracker, detect_surface
from .track import SceneState, Tracker, TrackedBall

__all__ = [
    "Detection",
    "detect_balls",
    "FELT_FALLBACK",
    "classify_hsv",
    "estimate_felt",
    "felt_distance",
    "hsv_distance",
    "Surface",
    "SurfaceTracker",
    "detect_surface",
    "SceneState",
    "Tracker",
    "TrackedBall",
]
