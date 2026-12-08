"""2x supersampled PIL drawing primitives for crisp, readable engineering diagrams."""

from __future__ import annotations

import math
from PIL import Image, ImageDraw

from diagtrace.themes import Theme, load_font

# Render at 2x resolution and downsample with LANCZOS for crisp anti-aliased lines, curves, and text.
SS = 2
WIDTH = 672   # 24 * 28px (exact multiple of Muse Glimmer 14x14 * 2x2 merge = 28px)
HEIGHT = 448  # 16 * 28px -> 384 merged image tokens


def new_canvas(theme: Theme, width: int = WIDTH, height: int = HEIGHT) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    w, h = width * SS, height * SS
    img = Image.new("RGB", (w, h), theme.bg)
    draw = ImageDraw.Draw(img)
    step = 28 * SS
    for x in range(step, w, step):
        draw.line([(x, 0), (x, h)], fill=theme.grid, width=1)
    for y in range(step, h, step):
        draw.line([(0, y), (w, y)], fill=theme.grid, width=1)
    return img, draw


def finalize_canvas(img: Image.Image, width: int = WIDTH, height: int = HEIGHT) -> Image.Image:
    return img.resize((width, height), Image.Resampling.LANCZOS)


def draw_title(draw: ImageDraw.ImageDraw, title: str, subtitle: str, theme: Theme, width: int = WIDTH) -> None:
    f_title = load_font(15 * SS, bold=True)
    f_sub = load_font(11 * SS, bold=False)
    draw.text((16 * SS, 10 * SS), title, fill=theme.text, font=f_title)
    if subtitle:
        bbox = draw.textbbox((0, 0), subtitle, font=f_sub)
        tw = bbox[2] - bbox[0]
        draw.text((width * SS - tw - 16 * SS, 13 * SS), subtitle, fill=theme.muted_text, font=f_sub)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    fill: str,
    *,
    size: int = 12,
    bold: bool = True,
    mono: bool = False,
) -> None:
    font = load_font(size * SS, bold=bold, mono=mono)
    lines = text.split("\n")
    line_heights = []
    line_widths = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_widths.append(bbox[2] - bbox[0])
        line_heights.append(bbox[3] - bbox[1])
    gap = 3 * SS
    total_h = sum(line_heights) + gap * (len(lines) - 1)
    y = cy * SS - total_h / 2
    for line, lw, lh in zip(lines, line_widths, line_heights):
        bbox = draw.textbbox((0, 0), line, font=font)
        draw.text((cx * SS - lw / 2 - bbox[0], y - bbox[1]), line, fill=fill, font=font)
        y += lh + gap


def draw_badge(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    theme: Theme,
    *,
    text_color: str | None = None,
    border_color: str | None = None,
    size: int = 11,
    mono: bool = True,
) -> None:
    font = load_font(size * SS, bold=True, mono=mono)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = 5 * SS, 3 * SS
    x0, y0 = cx * SS - tw / 2 - px, cy * SS - th / 2 - py
    x1, y1 = cx * SS + tw / 2 + px, cy * SS + th / 2 + py
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=4 * SS,
        fill=theme.badge_bg,
        outline=border_color or theme.badge_border,
        width=max(2, SS),
    )
    draw.text(
        (cx * SS - tw / 2 - bbox[0], cy * SS - th / 2 - bbox[1]),
        text,
        fill=text_color or theme.text,
        font=font,
    )


def draw_arrowhead(
    draw: ImageDraw.ImageDraw,
    tip_x: float,
    tip_y: float,
    angle_rad: float,
    color: str,
    *,
    length: float = 10.0,
    half_width: float = 5.0,
) -> None:
    tx, ty = tip_x * SS, tip_y * SS
    L, W = length * SS, half_width * SS
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    bx, by = tx - L * ca, ty - L * sa
    p1 = (bx - W * sa, by + W * ca)
    p2 = (bx + W * sa, by - W * ca)
    draw.polygon([(tx, ty), p1, p2], fill=color)


def draw_polyline_arrow(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    color: str,
    *,
    width: float = 2.2,
    dashed: bool = False,
    halo_color: str | None = None,
) -> None:
    w = max(2, int(round(width * SS)))
    pts = [(x * SS, y * SS) for x, y in points]
    if halo_color is not None and not dashed:
        draw.line(pts, fill=halo_color, width=w + 4 * SS, joint="curve")
    if not dashed:
        draw.line(pts, fill=color, width=w, joint="curve")
    else:
        dash_len = 8 * SS
        gap_len = 5 * SS
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist < 1e-3:
                continue
            dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
            pos = 0.0
            while pos < dist:
                end = min(pos + dash_len, dist)
                draw.line(
                    [(x0 + dx * pos, y0 + dy * pos), (x0 + dx * end, y0 + dy * end)],
                    fill=color,
                    width=w,
                )
                pos += dash_len + gap_len
    (x0, y0), (x1, y1) = points[-2], points[-1]
    angle = math.atan2(y1 - y0, x1 - x0)
    draw_arrowhead(draw, x1, y1, angle, color)


def quad_bezier_points(
    p0: tuple[float, float],
    ctrl: tuple[float, float],
    p1: tuple[float, float],
    steps: int = 24,
) -> list[tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u * u * p0[0] + 2 * u * t * ctrl[0] + t * t * p1[0]
        y = u * u * p0[1] + 2 * u * t * ctrl[1] + t * t * p1[1]
        pts.append((x, y))
    return pts


def draw_curved_arrow(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    curve_offset: float,
    color: str,
    *,
    width: float = 2.2,
    steps: int = 24,
    ctrl: tuple[float, float] | None = None,
) -> list[tuple[float, float]]:
    """Draws a quadratic Bezier arrow from p0 to p1 and returns sampled curve points."""
    if ctrl is None:
        mx, my = (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        dist = max(math.hypot(dx, dy), 1e-3)
        nx, ny = -dy / dist, dx / dist
        ctrl = (mx + nx * curve_offset, my + ny * curve_offset)
    pts = quad_bezier_points(p0, ctrl, p1, steps=steps)
    scaled = [(x * SS, y * SS) for x, y in pts]
    draw.line(scaled, fill=color, width=max(2, int(round(width * SS))), joint="curve")
    angle = math.atan2(p1[1] - ctrl[1], p1[0] - ctrl[0])
    draw_arrowhead(draw, p1[0], p1[1], angle, color)
    return pts


def draw_rounded_box(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    w: float,
    h: float,
    fill: str,
    border: str,
    *,
    radius: float = 8.0,
    border_width: float = 2.2,
) -> None:
    draw.rounded_rectangle(
        [(cx - w / 2) * SS, (cy - h / 2) * SS, (cx + w / 2) * SS, (cy + h / 2) * SS],
        radius=radius * SS,
        fill=fill,
        outline=border,
        width=max(2, int(round(border_width * SS))),
    )


def draw_diamond(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    w: float,
    h: float,
    fill: str,
    border: str,
    *,
    border_width: float = 2.2,
) -> None:
    pts = [
        (cx * SS, (cy - h / 2) * SS),
        ((cx + w / 2) * SS, cy * SS),
        (cx * SS, (cy + h / 2) * SS),
        ((cx - w / 2) * SS, cy * SS),
    ]
    draw.polygon(pts, fill=fill, outline=border, width=max(2, int(round(border_width * SS))))


def draw_circle_node(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    fill: str,
    border: str,
    *,
    double_ring: bool = False,
    border_width: float = 2.4,
) -> None:
    bw = max(2, int(round(border_width * SS)))
    draw.ellipse(
        [(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS],
        fill=fill,
        outline=border,
        width=bw,
    )
    if double_ring:
        ri = r - 4.5
        draw.ellipse(
            [(cx - ri) * SS, (cy - ri) * SS, (cx + ri) * SS, (cy + ri) * SS],
            outline=border,
            width=max(2, int(round(1.6 * SS))),
        )
