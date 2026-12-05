from dataclasses import dataclass, field
from enum import Enum

Point = tuple[float, float]


class BallColor(Enum):
    CUE = "white"
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    BROWN = "brown"
    BLUE = "blue"
    PINK = "pink"
    BLACK = "black"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h


@dataclass(frozen=True)
class Ball:
    x: float
    y: float
    radius: float
    color: BallColor
    confidence: float = 1.0

    @property
    def center(self) -> Point:
        return self.x, self.y


@dataclass(frozen=True)
class TableGeometry:
    inner_rect: Rect
    pockets: list[Point] = field(default_factory=list)


@dataclass(frozen=True)
class RaySegment:
    start: Point
    end: Point
    segment_type: str


@dataclass
class AimSolution:
    cue_ball: Ball | None = None
    target_ball: Ball | None = None
    ghost_ball_pos: Point | None = None
    segments: list[RaySegment] = field(default_factory=list)
    cut_angle_deg: float | None = None
    is_pocketed_hint: bool = False
    cue_scratch_hint: bool = False


@dataclass
class VisionResult:
    table: TableGeometry | None
    balls: list[Ball] = field(default_factory=list)
    cue_ball: Ball | None = None
    aim_direction: Point | None = None
    moving: bool = False
    status: str = ""


@dataclass
class FrameState:
    client_rect: Rect | None = None
    vision: VisionResult | None = None
    solution: AimSolution | None = None
    fps: float = 0.0
    latency_ms: float = 0.0
    status: str = "Waiting for game window"
    backend: str = ""
    captured_at: float = 0.0
    active: bool = False
    hwnd: int | None = None
