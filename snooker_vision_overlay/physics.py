"""Pure geometric aiming predictions; no rendering, timing, or simulation state.

``solve`` selects the first CUE ball. Segment types are ``cue_aim`` before the
first wall, ``cue_bounce`` after walls, ``target_path`` and ``cue_deflection``.
Only the incoming cue path bounces; outgoing paths stop at their
first ball, cushion or pocket. A pocket is a finite opening on the physical table
boundary, of half-width ``pocket_hit_tolerance_px`` along that boundary. Pocket
segments end at the boundary crossing, not necessarily at the pocket's center.
These are equal-mass, frictionless direction hints, not a full dynamics engine.
"""

from dataclasses import dataclass
import math

from .models import AimSolution, Ball, BallColor, Point, RaySegment, TableGeometry

_EPS = 1e-9


def _unit(vector: Point) -> Point:
    x, y = vector
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("direction must be finite and nonzero")
    scale = max(abs(x), abs(y))
    if scale == 0:
        raise ValueError("direction must be finite and nonzero")
    # Scaling also handles finite vectors whose unscaled norm would overflow.
    x, y = x / scale, y / scale
    length = math.hypot(x, y)
    return x / length, y / length


def _advance(origin: Point, direction: Point, distance: float) -> Point:
    return origin[0] + direction[0] * distance, origin[1] + direction[1] * distance


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


@dataclass(frozen=True)
class _Event:
    distance: float
    point: Point
    kind: str
    ball: Ball | None = None
    axes: tuple[bool, bool] = (False, False)


def _ball_distance(origin: Point, direction: Point, radius: float, ball: Ball) -> float | None:
    dx, dy = ball.x - origin[0], ball.y - origin[1]
    separation = math.hypot(dx, dy)
    combined_radius = radius + ball.radius
    approach = dx * direction[0] + dy * direction[1]
    if separation <= combined_radius + _EPS:
        # Detections may overlap. Only treat them as immediate impacts when
        # approaching; coincident centers have no usable collision normal.
        return 0.0 if separation > _EPS and approach > _EPS else None
    if approach <= 0:
        return None
    perpendicular = abs(dx * direction[1] - dy * direction[0])
    if perpendicular > combined_radius + _EPS:
        return None
    half_chord = math.sqrt(max(0.0, (combined_radius - perpendicular) *
                              (combined_radius + perpendicular)))
    distance = approach - half_chord
    return max(0.0, distance) if distance >= -_EPS else None


def _mouth_at(table: TableGeometry, edge: str, point: Point, tolerance: float) -> bool:
    rect = table.inner_rect
    vertical = edge in ("left", "right")
    fixed = {"left": rect.x, "right": rect.right,
             "top": rect.y, "bottom": rect.bottom}[edge]
    along = point[1] if vertical else point[0]
    low, high = (rect.y, rect.bottom) if vertical else (rect.x, rect.right)
    if along < low - _EPS or along > high + _EPS:
        return False
    for pocket in table.pockets:
        pocket_fixed = pocket[0] if vertical else pocket[1]
        pocket_along = pocket[1] if vertical else pocket[0]
        if (abs(pocket_fixed - fixed) <= _EPS and
                abs(along - pocket_along) <= tolerance + _EPS):
            return True
    return False


def _boundary_event(table: TableGeometry, origin: Point, direction: Point,
                    radius: float, tolerance: float) -> _Event:
    rect = table.inner_rect
    walls: list[tuple[float, int]] = []
    exits: list[tuple[float, bool]] = []
    # For each outgoing side, test its physical boundary opening before
    # constructing the radius-inset cushion. This permits pocket entry even
    # though the inset cushion would otherwise precede the boundary crossing.
    for axis, low, high, low_edge, high_edge in (
        (0, rect.x, rect.right, "left", "right"),
        (1, rect.y, rect.bottom, "top", "bottom"),
    ):
        component = direction[axis]
        if component == 0:
            continue
        positive = component > 0
        boundary = high if positive else low
        edge = high_edge if positive else low_edge
        exit_distance = (boundary - origin[axis]) / component
        crossing = _advance(origin, direction, exit_distance)
        opening = (exit_distance >= -_EPS and
                   _mouth_at(table, edge, crossing, tolerance))
        if exit_distance >= -_EPS:
            exits.append((max(0.0, exit_distance), opening))
        if not opening:
            cushion = boundary - radius if positive else boundary + radius
            # A ball detected slightly inside a cushion responds immediately.
            walls.append((max(0.0, (cushion - origin[axis]) / component), axis))

    events: list[_Event] = []
    if walls:
        distance = min(item[0] for item in walls)
        axes = tuple(any(axis == a and math.isclose(t, distance, rel_tol=1e-12,
                                                    abs_tol=_EPS)
                         for t, axis in walls) for a in (0, 1))
        events.append(_Event(distance, _advance(origin, direction, distance),
                             "wall", axes=axes))
    if exits:
        # Only the first physical boundary crossing can capture the ball.
        distance = min(item[0] for item in exits)
        if any(opening and math.isclose(t, distance, rel_tol=1e-12, abs_tol=_EPS)
               for t, opening in exits):
            events.append(_Event(distance, _advance(origin, direction, distance), "pocket"))
    # At least one direction component is nonzero and every outgoing side
    # contributes either a cushion or a physical pocket exit.
    return min(events, key=lambda event: (event.distance, event.kind != "pocket"))


def _next_event(table: TableGeometry, origin: Point, direction: Point,
                radius: float, obstacles: list[Ball], tolerance: float,
                limit: float | None = None) -> _Event:
    event = _boundary_event(table, origin, direction, radius, tolerance)
    if limit is not None and limit < event.distance:
        event = _Event(limit, _advance(origin, direction, limit), "end")
    for ball in obstacles:
        distance = _ball_distance(origin, direction, radius, ball)
        # A blocker wins ties with a pocket mouth or cushion.
        if distance is not None and distance <= event.distance:
            event = _Event(distance, _advance(origin, direction, distance), "ball", ball)
    return event


def _append_segment(solution: AimSolution, start: Point, end: Point, kind: str) -> None:
    if math.hypot(end[0] - start[0], end[1] - start[1]) > _EPS:
        solution.segments.append(RaySegment(start, end, kind))


def _validate(table: TableGeometry, balls: list[Ball], max_bounces: int,
              tolerance: float, deflection_length: float) -> None:
    if not isinstance(max_bounces, int) or max_bounces < 0:
        raise ValueError("max_bounces must be a nonnegative integer")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("pocket_hit_tolerance_px must be finite and nonnegative")
    if not math.isfinite(deflection_length) or deflection_length < 0:
        raise ValueError("deflection_line_length must be finite and nonnegative")
    rect = table.inner_rect
    if (not all(math.isfinite(value) for value in
                (rect.x, rect.y, rect.w, rect.h, rect.right, rect.bottom)) or
            rect.w <= 0 or rect.h <= 0):
        raise ValueError("table must have finite, positive dimensions")
    for pocket in table.pockets:
        if not all(math.isfinite(value) for value in pocket):
            raise ValueError("pocket coordinates must be finite")
    for ball in balls:
        if (not all(math.isfinite(value) for value in (ball.x, ball.y, ball.radius)) or
                ball.radius <= 0 or ball.radius * 2 >= min(rect.w, rect.h)):
            raise ValueError("balls must have finite centers and positive radii that fit the table")


def solve(table: TableGeometry, balls: list[Ball], direction: Point, *,
          max_bounces=2, pocket_hit_tolerance_px=18.0,
          deflection_line_length=120.0) -> AimSolution:
    """Predict the first cue impact and its outgoing direction hints.

    ``max_bounces`` counts reflections, so zero still draws the initial path to
    its first event. Ball impact ends the incoming cue trace. The object ball
    travels along the contact normal; the cue deflects along ``d - dot(d,n)n``.
    The deflection length is a maximum geometric length, independent of speed.
    Scratch hints include direct cue pocket entries and post-impact deflections.

    Missing cue balls yield an empty solution. Invalid directions, geometry,
    radii, or options raise ``ValueError``. Touching/overlapping detections only
    collide when approaching; coincident detections are ignored. Inputs are not
    mutated. Pockets must lie on a physical boundary to form an opening.
    """
    incoming = _unit(direction)
    _validate(table, balls, max_bounces, pocket_hit_tolerance_px, deflection_line_length)
    cue = next((ball for ball in balls if ball.color == BallColor.CUE), None)
    solution = AimSolution(cue_ball=cue)
    if cue is None:
        return solution

    # A coincident detection cannot provide a collision normal and is usually
    # a duplicate of the cue. Exclude it for the whole path, including rebounds.
    obstacles = [ball for ball in balls if ball is not cue and
                 math.hypot(ball.x - cue.x, ball.y - cue.y) > _EPS]
    position = cue.center
    event = None
    for bounce in range(max_bounces + 1):
        event = _next_event(table, position, incoming, cue.radius, obstacles,
                            pocket_hit_tolerance_px)
        _append_segment(solution, position, event.point,
                        "cue_aim" if bounce == 0 else "cue_bounce")
        if event.kind == "pocket":
            solution.cue_scratch_hint = True
            return solution
        if event.kind == "ball":
            break
        if bounce == max_bounces:
            return solution
        incoming = (-incoming[0] if event.axes[0] else incoming[0],
                    -incoming[1] if event.axes[1] else incoming[1])
        position = event.point

    if event is None or event.ball is None:
        return solution
    target = event.ball
    solution.target_ball = target
    solution.ghost_ball_pos = event.point
    normal = _unit((target.x - event.point[0], target.y - event.point[1]))
    transferred = max(0.0, min(1.0, _dot(incoming, normal)))
    solution.cut_angle_deg = math.degrees(math.acos(transferred))
    remaining = [ball for ball in obstacles if ball is not target]
    if transferred > _EPS:
        target_event = _next_event(table, target.center, normal, target.radius,
                                   remaining, pocket_hit_tolerance_px)
        _append_segment(solution, target.center, target_event.point, "target_path")
        solution.is_pocketed_hint = target_event.kind == "pocket"

    residual = (incoming[0] - transferred * normal[0],
                incoming[1] - transferred * normal[1])
    if math.hypot(*residual) > _EPS and deflection_line_length > 0:
        deflection = _unit(residual)
        cue_event = _next_event(table, event.point, deflection, cue.radius,
                                remaining, pocket_hit_tolerance_px,
                                limit=deflection_line_length)
        _append_segment(solution, event.point, cue_event.point, "cue_deflection")
        solution.cue_scratch_hint = cue_event.kind == "pocket"
    return solution
