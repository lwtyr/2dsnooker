"""Render four aiming fixtures to a PNG without opening a GUI.

Run from the project root::

    python -B -m snooker_vision_overlay.physics_demo --output /path/to/demo.png

Matplotlib is needed only for this optional demo. The default output lives in
this machine's temporary directory, leaving project files untouched.
"""

import argparse
from pathlib import Path
import tempfile

from .models import Ball, BallColor, Rect, TableGeometry
from .physics import solve


_STYLES = {
    "cue_aim": ("#ffffff", "-"),
    "cue_bounce": ("#59d9ff", "--"),
    "target_path": ("#ffd166", "-"),
    "cue_deflection": ("#ff8fe2", ":"),
}


def render(output: str | Path) -> Path:
    """Save a 2-by-2 head-on/cut/bounce/pocket fixture image using Agg."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".png":
        raise ValueError("output must have a .png extension")
    table = TableGeometry(Rect(0, 0, 1000, 500))
    fixtures = [
        ("Head-on", table,
         [Ball(100, 250, 10, BallColor.CUE), Ball(300, 250, 10, BallColor.RED)],
         (1, 0), 0),
        ("Cut", table,
         [Ball(100, 200, 10, BallColor.CUE), Ball(300, 210, 10, BallColor.RED)],
         (1, 0), 0),
        ("Wall bounce", table,
         [Ball(200, 100, 10, BallColor.CUE), Ball(400, 100, 10, BallColor.RED)],
         (-1, 0), 1),
        ("Pocket opening", TableGeometry(table.inner_rect, [(500, 0)]),
         [Ball(500, 420, 10, BallColor.CUE), Ball(500, 220, 10, BallColor.RED)],
         (0, -1), 0),
    ]
    figure = Figure(figsize=(14, 8), facecolor="#101820")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).flat
    for ax, (title, geometry, balls, direction, bounces) in zip(axes, fixtures):
        result = solve(geometry, balls, direction, max_bounces=bounces)
        rect = geometry.inner_rect
        ax.set_facecolor("#101820")
        ax.add_patch(Rectangle((rect.x, rect.y), rect.w, rect.h,
                               facecolor="#17634a", edgecolor="#b99158", linewidth=5))
        for pocket in geometry.pockets:
            ax.add_patch(Circle(pocket, 18, facecolor="#070b0e", edgecolor="#b99158",
                                linewidth=1.5, zorder=4))
        for segment in result.segments:
            color, style = _STYLES[segment.segment_type]
            ax.plot([segment.start[0], segment.end[0]],
                    [segment.start[1], segment.end[1]],
                    color=color, linestyle=style, linewidth=2, zorder=2)
            # Interior arrows make overlapping incoming/rebound paths legible.
            dx = segment.end[0] - segment.start[0]
            dy = segment.end[1] - segment.start[1]
            ax.annotate("", xy=(segment.start[0] + 0.70 * dx,
                                segment.start[1] + 0.70 * dy),
                        xytext=(segment.start[0] + 0.55 * dx,
                                segment.start[1] + 0.55 * dy),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2},
                        zorder=3)
        for ball in balls:
            fill = "#f7f7f7" if ball.color == BallColor.CUE else "#e64848"
            ax.add_patch(Circle(ball.center, ball.radius, facecolor=fill,
                                edgecolor="#172126", linewidth=1, zorder=5))
        if result.ghost_ball_pos is not None:
            ax.add_patch(Circle(result.ghost_ball_pos, result.cue_ball.radius,
                                fill=False, edgecolor="white", linestyle="--",
                                linewidth=1.5, zorder=6))
        angle = "n/a" if result.cut_angle_deg is None else f"{result.cut_angle_deg:.1f} deg"
        ax.set_title(f"{title} | cut: {angle}", color="white", fontsize=12, pad=10)
        ax.text(0.02, -0.06,
                f"Target pocket: {'yes' if result.is_pocketed_hint else 'no'}"
                f"    Cue scratch: {'yes' if result.cue_scratch_hint else 'no'}",
                transform=ax.transAxes, color="#cfdae2", fontsize=9)
        ax.set_xlim(rect.x - 25, rect.right + 25)
        ax.set_ylim(rect.bottom + 25, rect.y - 25)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [Line2D([0], [0], color=color, linestyle=style, linewidth=2, label=kind)
               for kind, (color, style) in _STYLES.items()]
    figure.legend(handles=handles, loc="lower center", ncol=4,
                  facecolor="#101820", edgecolor="#415464", labelcolor="white")
    figure.suptitle("Snooker geometry fixtures", color="white", fontsize=18, y=0.97)
    figure.subplots_adjust(left=0.03, right=0.97, top=0.90, bottom=0.12,
                           hspace=0.30, wspace=0.08)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="png", dpi=160, facecolor=figure.get_facecolor())
    figure.clear()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(tempfile.gettempdir()) / "snooker_physics_demo.png",
                        help="PNG output path (default: system temporary directory)")
    args = parser.parse_args()
    print(render(args.output))


if __name__ == "__main__":
    main()
