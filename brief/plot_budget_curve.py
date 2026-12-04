"""Draw "correct within B tokens" against B for several runs of the eval, as one SVG. Standard library only.

    python brief/plot_budget_curve.py --out <file.svg> --run "<label>=<run_eval output dir>" [--run ...]

Each run is read from its ``summary.json``: the mean of ``acc_at`` over the sampling seeds. At most four runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brief.scoring import BUDGETS  # noqa: E402

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")  # one fixed colour per run, in the order given
WIDTH, HEIGHT = 760, 430
LEFT, RIGHT, TOP, BOTTOM = 56, 250, 64, 52
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABEL_GAP = 16  # least distance between two end labels


def read_curve(directory: str) -> list[float]:
    acc_at = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))["across_seeds"]["acc_at"]
    return [acc_at[str(b)] for b in BUDGETS]


def spread_labels(ys: list[float]) -> list[float]:
    """Move label heights apart, lowest first, so that no two sit closer than LABEL_GAP."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    placed = list(ys)
    for before, i in zip(order, order[1:], strict=False):
        placed[i] = max(placed[i], placed[before] + LABEL_GAP)
    return placed


def draw(curves: dict[str, list[float]], title: str) -> str:
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM
    x = [LEFT + plot_w * k / (len(BUDGETS) - 1) for k in range(len(BUDGETS))]  # budgets double, so even steps

    def y(value: float) -> float:
        return TOP + plot_h * (1 - value)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="13">',
        f"<title>{title}</title>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        f'<text x="{LEFT}" y="26" fill="{INK}" font-size="16" font-weight="600">{title}</text>',
        f'<text x="{LEFT}" y="46" fill="{MUTED}">Share of items answered correctly within the token budget</text>',
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1):
        out.append(
            f'<line x1="{LEFT}" x2="{LEFT + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            f'stroke="{AXIS if tick == 0 else GRID}"/>'
        )
        out.append(f'<text x="{LEFT - 8}" y="{y(tick) + 4:.1f}" fill="{MUTED}" text-anchor="end">{tick:.2f}</text>')
    for xk, budget in zip(x, BUDGETS, strict=True):
        out.append(f'<text x="{xk:.1f}" y="{TOP + plot_h + 20}" fill="{MUTED}" text-anchor="middle">{budget:,}</text>')
    out.append(
        f'<text x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 8}" fill="{MUTED}" text-anchor="middle">'
        "token budget B (completion tokens, reasoning included)</text>"
    )
    ends = spread_labels([y(values[-1]) for values in curves.values()])
    for (label, values), color, end in zip(curves.items(), COLORS, ends, strict=False):
        points = " ".join(f"{xk:.1f},{y(v):.1f}" for xk, v in zip(x, values, strict=True))
        out.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
        )
        for xk, v, budget in zip(x, values, BUDGETS, strict=True):
            out.append(
                f'<circle cx="{xk:.1f}" cy="{y(v):.1f}" r="4" fill="{color}" stroke="#ffffff" '
                f'stroke-width="2"><title>{label}, B = {budget:,}: {v:.3f}</title></circle>'
            )
        out.append(f'<circle cx="{x[-1] + 16:.1f}" cy="{end - 4:.1f}" r="4" fill="{color}"/>')
        out.append(f'<text x="{x[-1] + 26:.1f}" y="{end:.1f}" fill="{INK}">{label}</text>')
    return "\n".join([*out, "</svg>"]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help='"<label>=<run_eval output directory>"')
    ap.add_argument("--title", default="Correct within a token budget")
    ap.add_argument("--out", required=True, help="the SVG file to write")
    args = ap.parse_args()
    if len(args.run) > len(COLORS):
        ap.error(f"at most {len(COLORS)} runs fit one chart")
    curves = {label: read_curve(directory) for label, directory in (run.split("=", 1) for run in args.run)}
    Path(args.out).write_text(draw(curves, args.title), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
