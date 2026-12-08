"""Deterministic programmatic generators for 4 visual engineering diagram families:
1. flowchart: Conditional control-flow pipeline execution (final integer value)
2. dag_path: Weighted directed acyclic service/build graph (shortest or critical path cost)
3. fsm: Labeled finite state machine execution over an input tape (final state name)
4. circuit: Multi-layer digital logic gate circuit evaluation (3-bit binary output Y2Y1Y0)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any

from PIL import Image

from diagtrace.draw import (
    HEIGHT,
    SS,
    WIDTH,
    draw_arrowhead,
    draw_badge,
    draw_centered_text,
    draw_circle_node,
    draw_curved_arrow,
    draw_diamond,
    draw_polyline_arrow,
    draw_rounded_box,
    draw_title,
    finalize_canvas,
    new_canvas,
)
from diagtrace.themes import OOD_THEMES, TRAIN_THEMES, Theme, load_font

FAMILIES = ("flowchart", "dag_path", "fsm", "circuit")


@dataclass(frozen=True)
class DiagramItem:
    item_id: str
    family: str
    seed: int
    ood: bool
    theme: str
    prompt: str
    answer: str
    trace: str
    spec_hash: str
    image: Image.Image
    metadata: dict[str, Any]


def _pick_theme(rng: random.Random, ood: bool) -> Theme:
    pool = OOD_THEMES if ood else TRAIN_THEMES
    return rng.choice(pool)


def _spec_hash(family: str, spec: dict[str, Any]) -> str:
    payload = json.dumps({"family": family, "spec": spec}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# 1. FLOWCHART: conditional pipeline execution
# ---------------------------------------------------------------------------
def _apply_op(x: int, op: str, arg: int) -> int:
    if op == "+":
        return x + arg
    if op == "-":
        return x - arg
    if op == "*":
        return x * arg
    raise ValueError(op)


def _eval_cond(x: int, k: int, kind: str, thresh: int) -> bool:
    if kind == "x>":
        return x > thresh
    if kind == "x<=":
        return x <= thresh
    if kind == "x%2==0":
        return (x % 2) == 0
    if kind == "k==1":
        return k == 1
    if kind == "x+k>":
        return (x + k) > thresh
    raise ValueError(kind)


def _cond_label(kind: str, thresh: int) -> str:
    if kind == "x>":
        return f"x > {thresh}?"
    if kind == "x<=":
        return f"x <= {thresh}?"
    if kind == "x%2==0":
        return "x even?"
    if kind == "k==1":
        return "flag == 1?"
    if kind == "x+k>":
        return f"x+flag > {thresh}?"
    raise ValueError(kind)


def generate_flowchart(seed: int, *, ood: bool = False) -> DiagramItem:
    """3-stage (ID) or 4-stage (OOD) conditional flowchart with crossing YES/NO branches."""
    rng = random.Random(seed)
    theme = _pick_theme(rng, ood)

    x0 = rng.randint(2, 14)
    flag = rng.randint(0, 1)
    # Stage 0: initial transform box
    op0 = rng.choice(["+", "*"])
    arg0 = rng.randint(2, 7) if op0 == "+" else rng.choice([2, 3])

    # Build a clean 3-row (ID) or 4-row (OOD) left-to-right column grid:
    # Col 0: START -> Box0 -> Dec1
    # Col 1: Dec1 branches to Top1 (B1) / Bot1 (B2) -> each connects to Dec2 (or merges & splits)
    # Actually let's use a 4-column DAG of stages so arrows can cross between upper/lower lanes!
    # Columns: [START+B0] -> [D1] -> [B1a, B1b] -> [D2a, D2b] -> [B2a, B2b] -> [END]
    # For OOD: add a final decision D3 before END!
    def rand_box() -> tuple[str, int]:
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            return op, rng.choice([2, 3])
        return op, rng.randint(2, 9)

    def rand_cond(cur_x_hint: int) -> tuple[str, int]:
        kind = rng.choice(["x>", "x<=", "x%2==0", "k==1", "x+k>"])
        thresh = max(3, cur_x_hint + rng.randint(-4, 4))
        return kind, thresh

    x_after_0 = _apply_op(x0, op0, arg0)
    d1 = rand_cond(x_after_0)
    b1_top = rand_box()
    b1_bot = rand_box()
    # Randomly decide whether YES goes top or bottom (so model MUST read YES/NO labels!)
    d1_yes_top = rng.choice([True, False])

    # Middle decisions: one in top lane, one in bottom lane
    d2_top = rand_cond(_apply_op(x_after_0, *b1_top))
    d2_bot = rand_cond(_apply_op(x_after_0, *b1_bot))
    d2_top_yes_top = rng.choice([True, False])
    d2_bot_yes_top = rng.choice([True, False])

    b2_top = rand_box()
    b2_bot = rand_box()

    # Optional OOD extra post-merge decision + branch before END
    d3 = rand_cond(x_after_0 + 5) if ood else None
    d3_yes_top = rng.choice([True, False])
    b3_top = rand_box() if ood else None
    b3_bot = rand_box() if ood else None

    # Execute exact ground-truth trace
    steps: list[str] = [f"Start with x={x0}, flag={flag}."]
    x = _apply_op(x0, op0, arg0)
    steps.append(f"Apply N0 (x = x {op0} {arg0}) -> x={x}.")

    c1 = _eval_cond(x, flag, *d1)
    lane = "top" if (c1 == d1_yes_top) else "bot"
    steps.append(f"Check D1 ({_cond_label(*d1)}): {'YES' if c1 else 'NO'} -> go to {'T1' if lane == 'top' else 'B1'}.")

    op, arg = b1_top if lane == "top" else b1_bot
    x = _apply_op(x, op, arg)
    steps.append(f"Apply {'T1' if lane == 'top' else 'B1'} (x = x {op} {arg}) -> x={x}.")

    if lane == "top":
        c2 = _eval_cond(x, flag, *d2_top)
        lane2 = "top" if (c2 == d2_top_yes_top) else "bot"
        steps.append(
            f"Check D2T ({_cond_label(*d2_top)}): {'YES' if c2 else 'NO'} -> go to {'T2' if lane2 == 'top' else 'B2'}."
        )
    else:
        c2 = _eval_cond(x, flag, *d2_bot)
        lane2 = "top" if (c2 == d2_bot_yes_top) else "bot"
        steps.append(
            f"Check D2B ({_cond_label(*d2_bot)}): {'YES' if c2 else 'NO'} -> go to {'T2' if lane2 == 'top' else 'B2'}."
        )

    op, arg = b2_top if lane2 == "top" else b2_bot
    x = _apply_op(x, op, arg)
    steps.append(f"Apply {'T2' if lane2 == 'top' else 'B2'} (x = x {op} {arg}) -> x={x}.")

    if ood:
        assert d3 is not None and b3_top is not None and b3_bot is not None
        c3 = _eval_cond(x, flag, *d3)
        lane3 = "top" if (c3 == d3_yes_top) else "bot"
        steps.append(
            f"Check D3 ({_cond_label(*d3)}): {'YES' if c3 else 'NO'} -> go to {'T3' if lane3 == 'top' else 'B3'}."
        )
        op, arg = b3_top if lane3 == "top" else b3_bot
        x = _apply_op(x, op, arg)
        steps.append(f"Apply {'T3' if lane3 == 'top' else 'B3'} (x = x {op} {arg}) -> x={x}.")

    steps.append(f"Reach END. Final answer: {x}")

    # Render crisp diagram
    img, draw = new_canvas(theme)
    draw_title(
        draw,
        "Control-Flow Pipeline" if not ood else "Pipeline Execution Graph (Extended)",
        f"Inputs: x = {x0}, flag = {flag}",
        theme,
    )

    if not ood:
        # 5 horizontal columns across WIDTH=672
        p_start = (62, 110)
        p_b0 = (62, 224)
        p_d1 = (176, 224)
        p_b1t, p_b1b = (298, 126), (298, 326)
        p_d2t, p_d2b = (426, 126), (426, 326)
        p_b2t, p_b2b = (552, 126), (552, 326)
        p_end = (618, 224)

        # Edges first (underneath nodes)
        draw_polyline_arrow(draw, [(62, 130), (62, 198)], theme.edge)
        draw_polyline_arrow(draw, [(104, 224), (124, 224)], theme.edge)

        # D1 -> B1T (top) and B1B (bottom)
        col_top = theme.edge_yes if d1_yes_top else theme.edge_no
        col_bot = theme.edge_no if d1_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(176, 184), (176, 126), (252, 126)], col_top, dashed=not d1_yes_top)
        draw_badge(draw, 210, 126, "YES" if d1_yes_top else "NO", theme, text_color=col_top, border_color=col_top, size=10)
        draw_polyline_arrow(draw, [(176, 264), (176, 326), (252, 326)], col_bot, dashed=d1_yes_top)
        draw_badge(draw, 210, 326, "NO" if d1_yes_top else "YES", theme, text_color=col_bot, border_color=col_bot, size=10)

        # B1 -> D2
        draw_polyline_arrow(draw, [(344, 126), (374, 126)], theme.edge)
        draw_polyline_arrow(draw, [(344, 326), (374, 326)], theme.edge)

        # D2T -> B2T (straight) and B2B (diagonal cross!)
        c_tt = theme.edge_yes if d2_top_yes_top else theme.edge_no
        c_tb = theme.edge_no if d2_top_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(478, 126), (508, 126)], c_tt, dashed=not d2_top_yes_top)
        draw_polyline_arrow(draw, [(426, 164), (426, 198), (528, 286), (528, 300)], c_tb, dashed=d2_top_yes_top)

        # D2B -> B2B (straight) and B2T (diagonal cross!)
        c_bt = theme.edge_yes if d2_bot_yes_top else theme.edge_no
        c_bb = theme.edge_no if d2_bot_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(478, 326), (508, 326)], c_bb, dashed=d2_bot_yes_top)
        draw_polyline_arrow(draw, [(426, 288), (426, 254), (528, 166), (528, 152)], c_bt, dashed=not d2_bot_yes_top)

        # Draw crossing & straight badges on top of all edges
        draw_badge(draw, 492, 108, "YES" if d2_top_yes_top else "NO", theme, text_color=c_tt, border_color=c_tt, size=9)
        draw_badge(draw, 446, 212, "NO" if d2_top_yes_top else "YES", theme, text_color=c_tb, border_color=c_tb, size=9)
        draw_badge(draw, 492, 344, "NO" if d2_bot_yes_top else "YES", theme, text_color=c_bb, border_color=c_bb, size=9)
        draw_badge(draw, 504, 188, "YES" if d2_bot_yes_top else "NO", theme, text_color=c_bt, border_color=c_bt, size=9)

        # B2 -> END
        draw_polyline_arrow(draw, [(596, 126), (618, 126), (618, 198)], theme.edge)
        draw_polyline_arrow(draw, [(596, 326), (618, 326), (618, 250)], theme.edge)

        # Nodes
        draw_rounded_box(draw, *p_start, 78, 38, theme.start_fill, theme.node_border, radius=18)
        draw_centered_text(draw, *p_start, "START", theme.text, size=12)
        draw_rounded_box(draw, *p_b0, 84, 50, theme.node_fill, theme.node_border)
        draw_centered_text(draw, *p_b0, f"N0\nx = x {op0} {arg0}", theme.text, size=11, mono=True)
        draw_diamond(draw, *p_d1, 104, 78, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d1, f"D1\n{_cond_label(*d1)}", theme.text, size=10, mono=True)

        for pos, name, (op, arg) in ((p_b1t, "T1", b1_top), (p_b1b, "B1", b1_bot), (p_b2t, "T2", b2_top), (p_b2b, "B2", b2_bot)):
            draw_rounded_box(draw, *pos, 88, 50, theme.node_fill, theme.node_border)
            draw_centered_text(draw, *pos, f"{name}\nx = x {op} {arg}", theme.text, size=11, mono=True)

        draw_diamond(draw, *p_d2t, 104, 74, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d2t, f"D2T\n{_cond_label(*d2_top)}", theme.text, size=10, mono=True)
        draw_diamond(draw, *p_d2b, 104, 74, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d2b, f"D2B\n{_cond_label(*d2_bot)}", theme.text, size=10, mono=True)

        draw_rounded_box(draw, *p_end, 70, 48, theme.end_fill, theme.node_border, radius=18)
        draw_centered_text(draw, *p_end, "END", theme.text, size=12)
    else:
        # OOD: 2-tier snake layout with 3 decision stages (D1 -> B1 -> D2 -> B2 -> D3 -> B3 -> END)
        # Top half (left to right): START(54,84) -> N0(54,158) -> D1(154,158) -> T1(264,96)/B1(264,218) -> D2T(382,96)/D2B(382,218) -> T2(500,96)/B2(500,218)
        # Bottom half: -> D3(598,296) -> T3(468,354) / B3(468,412) -> END(318,382)
        p_start = (54, 82)
        p_b0 = (54, 162)
        p_d1 = (154, 162)
        p_b1t, p_b1b = (264, 96), (264, 224)
        p_d2t, p_d2b = (382, 96), (382, 224)
        p_b2t, p_b2b = (500, 96), (500, 224)
        p_d3 = (594, 306)
        p_b3t, p_b3b = (430, 326), (430, 398)
        p_end = (268, 362)

        draw_polyline_arrow(draw, [(54, 100), (54, 138)], theme.edge)
        draw_polyline_arrow(draw, [(92, 162), (108, 162)], theme.edge)

        col_top = theme.edge_yes if d1_yes_top else theme.edge_no
        col_bot = theme.edge_no if d1_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(154, 126), (154, 96), (222, 96)], col_top, dashed=not d1_yes_top)
        draw_badge(draw, 186, 96, "YES" if d1_yes_top else "NO", theme, text_color=col_top, border_color=col_top, size=9)
        draw_polyline_arrow(draw, [(154, 198), (154, 224), (222, 224)], col_bot, dashed=d1_yes_top)
        draw_badge(draw, 186, 224, "NO" if d1_yes_top else "YES", theme, text_color=col_bot, border_color=col_bot, size=9)

        draw_polyline_arrow(draw, [(306, 96), (334, 96)], theme.edge)
        draw_polyline_arrow(draw, [(306, 224), (334, 224)], theme.edge)

        c_tt = theme.edge_yes if d2_top_yes_top else theme.edge_no
        c_tb = theme.edge_no if d2_top_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(430, 96), (458, 96)], c_tt, dashed=not d2_top_yes_top)
        draw_polyline_arrow(draw, [(382, 130), (382, 152), (480, 196), (480, 200)], c_tb, dashed=d2_top_yes_top)

        c_bt = theme.edge_yes if d2_bot_yes_top else theme.edge_no
        c_bb = theme.edge_no if d2_bot_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(430, 224), (458, 224)], c_bb, dashed=d2_bot_yes_top)
        draw_polyline_arrow(draw, [(382, 190), (382, 170), (480, 126), (480, 120)], c_bt, dashed=not d2_bot_yes_top)

        # Draw badges after both crossing diagonals so no line ever crosses badge text
        draw_badge(draw, 444, 78, "YES" if d2_top_yes_top else "NO", theme, text_color=c_tt, border_color=c_tt, size=8)
        draw_badge(draw, 404, 146, "NO" if d2_top_yes_top else "YES", theme, text_color=c_tb, border_color=c_tb, size=8)
        draw_badge(draw, 444, 242, "NO" if d2_bot_yes_top else "YES", theme, text_color=c_bb, border_color=c_bb, size=8)
        draw_badge(draw, 464, 144, "YES" if d2_bot_yes_top else "NO", theme, text_color=c_bt, border_color=c_bt, size=8)

        # B2 -> D3
        draw_polyline_arrow(draw, [(542, 96), (594, 96), (594, 268)], theme.edge)
        draw_polyline_arrow(draw, [(542, 224), (582, 224), (582, 272)], theme.edge)

        # D3 -> B3T / B3B
        c3t = theme.edge_yes if d3_yes_top else theme.edge_no
        c3b = theme.edge_no if d3_yes_top else theme.edge_yes
        draw_polyline_arrow(draw, [(544, 306), (510, 306), (510, 326), (474, 326)], c3t, dashed=not d3_yes_top)
        draw_badge(draw, 514, 306, "YES" if d3_yes_top else "NO", theme, text_color=c3t, border_color=c3t, size=9)
        draw_polyline_arrow(draw, [(594, 344), (594, 398), (474, 398)], c3b, dashed=d3_yes_top)
        draw_badge(draw, 536, 398, "NO" if d3_yes_top else "YES", theme, text_color=c3b, border_color=c3b, size=9)

        # B3 -> END
        draw_polyline_arrow(draw, [(386, 326), (344, 326), (344, 354), (306, 354)], theme.edge)
        draw_polyline_arrow(draw, [(386, 398), (344, 398), (344, 370), (306, 370)], theme.edge)

        draw_rounded_box(draw, *p_start, 72, 34, theme.start_fill, theme.node_border, radius=16)
        draw_centered_text(draw, *p_start, "START", theme.text, size=11)
        draw_rounded_box(draw, *p_b0, 76, 46, theme.node_fill, theme.node_border)
        draw_centered_text(draw, *p_b0, f"N0\nx=x{op0}{arg0}", theme.text, size=10, mono=True)
        draw_diamond(draw, *p_d1, 92, 70, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d1, f"D1\n{_cond_label(*d1)}", theme.text, size=9, mono=True)

        assert b3_top is not None and b3_bot is not None and d3 is not None
        for pos, name, (op, arg) in (
            (p_b1t, "T1", b1_top),
            (p_b1b, "B1", b1_bot),
            (p_b2t, "T2", b2_top),
            (p_b2b, "B2", b2_bot),
            (p_b3t, "T3", b3_top),
            (p_b3b, "B3", b3_bot),
        ):
            draw_rounded_box(draw, *pos, 84, 44, theme.node_fill, theme.node_border)
            draw_centered_text(draw, *pos, f"{name}\nx=x{op}{arg}", theme.text, size=10, mono=True)

        draw_diamond(draw, *p_d2t, 96, 66, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d2t, f"D2T\n{_cond_label(*d2_top)}", theme.text, size=9, mono=True)
        draw_diamond(draw, *p_d2b, 96, 66, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d2b, f"D2B\n{_cond_label(*d2_bot)}", theme.text, size=9, mono=True)
        draw_diamond(draw, *p_d3, 100, 74, theme.decision_fill, theme.node_border)
        draw_centered_text(draw, *p_d3, f"D3\n{_cond_label(*d3)}", theme.text, size=9, mono=True)

        draw_rounded_box(draw, *p_end, 72, 44, theme.end_fill, theme.node_border, radius=16)
        draw_centered_text(draw, *p_end, "END", theme.text, size=11)

    spec = {
        "ood": ood,
        "x0": x0,
        "flag": flag,
        "op0": [op0, arg0],
        "d1": [d1, d1_yes_top],
        "b1": [b1_top, b1_bot],
        "d2": [d2_top, d2_top_yes_top, d2_bot, d2_bot_yes_top],
        "b2": [b2_top, b2_bot],
        "d3": [d3, d3_yes_top, b3_top, b3_bot] if ood else None,
    }
    prompt = (
        f"Trace the flowchart in the image from START to END with initial inputs x = {x0} and flag = {flag}. "
        f"Show your step-by-step trace briefly, then give the final integer value of x on the last line as: "
        f"Final answer: <integer>"
    )
    return DiagramItem(
        item_id=f"flowchart_{'ood' if ood else 'id'}_{seed}",
        family="flowchart",
        seed=seed,
        ood=ood,
        theme=theme.name,
        prompt=prompt,
        answer=str(x),
        trace="\n".join(steps),
        spec_hash=_spec_hash("flowchart", spec),
        image=finalize_canvas(img),
        metadata={"x0": x0, "flag": flag},
    )


# ---------------------------------------------------------------------------
# 2. DAG_PATH: Weighted directed acyclic graph (shortest / critical path)
# ---------------------------------------------------------------------------
_ID_DAG_NAMES = ("A", "B", "C", "D", "E", "F", "G")
_OOD_DAG_NAMES = ("ING", "PRS", "CCH", "AUT", "RNK", "MRG", "AGG", "SRV")


def generate_dag_path(seed: int, *, ood: bool = False) -> DiagramItem:
    rng = random.Random(seed)
    theme = _pick_theme(rng, ood)

    mode = rng.choice(["min", "max"])
    # Layers:
    # ID:  1 -> 2 -> 2 -> 1 (6 nodes) or 1 -> 2 -> 3 -> 1 (7 nodes)
    # OOD: 1 -> 3 -> 3 -> 1 (8 nodes) with extra cross-layer edges
    if not ood:
        layer_sizes = rng.choice([(1, 2, 2, 1), (1, 2, 3, 1)])
        pool = list(_ID_DAG_NAMES)
    else:
        layer_sizes = (1, 3, 3, 1)
        pool = list(_OOD_DAG_NAMES)

    n_nodes = sum(layer_sizes)
    names = ["START", *pool[: n_nodes - 2], "END"]
    layers: list[list[int]] = []
    idx = 0
    for sz in layer_sizes:
        layers.append(list(range(idx, idx + sz)))
        idx += sz

    # Build directed edges between adjacent layers + 2-3 skip edges (layer 0->2 or 1->3)
    edges: dict[tuple[int, int], int] = {}
    for li in range(len(layers) - 1):
        src_layer, dst_layer = layers[li], layers[li + 1]
        # Ensure every src has >=1 outgoing and every dst has >=1 incoming
        for u in src_layer:
            v = rng.choice(dst_layer)
            edges[(u, v)] = rng.randint(2, 18)
        for v in dst_layer:
            if not any(dst == v for _, dst in edges):
                u = rng.choice(src_layer)
                edges[(u, v)] = rng.randint(2, 18)
        # Add cross edges
        for u in src_layer:
            for v in dst_layer:
                if (u, v) not in edges and rng.random() < (0.72 if not ood else 0.68):
                    edges[(u, v)] = rng.randint(2, 18)

    # Add 2 skip edges ONLY along outer top/bottom lanes so skip arcs cleanly bypass all middle nodes!
    skip_candidates = [
        (0, layers[2][0]),
        (0, layers[2][-1]),
        (layers[1][0], n_nodes - 1),
        (layers[1][-1], n_nodes - 1),
    ]
    rng.shuffle(skip_candidates)
    for u, v in skip_candidates[: (2 if not ood else 3)]:
        edges[(u, v)] = rng.randint(4, 24)

    # Exact DP for min or max path from 0 to n_nodes-1
    adj: dict[int, list[tuple[int, int]]] = {i: [] for i in range(n_nodes)}
    for (u, v), w in sorted(edges.items()):
        adj[u].append((v, w))

    best = [float("inf") if mode == "min" else float("-inf")] * n_nodes
    parent: list[int | None] = [None] * n_nodes
    best[0] = 0
    for u in range(n_nodes):
        if math.isinf(best[u]):
            continue
        for v, w in adj[u]:
            cand = best[u] + w
            if (mode == "min" and cand < best[v]) or (mode == "max" and cand > best[v]):
                best[v] = cand
                parent[v] = u

    ans = int(best[n_nodes - 1])
    path = []
    cur: int | None = n_nodes - 1
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()

    # Build clean trace
    dp_lines = [f"Compute {'minimum' if mode == 'min' else 'maximum'} cost from START to each node:"]
    dp_lines.append("START = 0")
    for v in range(1, n_nodes):
        incoming = [(u, edges[(u, v)]) for u in range(v) if (u, v) in edges]
        terms = [f"{names[u]}({int(best[u])})+{w}={int(best[u]) + w}" for u, w in incoming]
        op_name = "min" if mode == "min" else "max"
        dp_lines.append(f"{names[v]} = {op_name}({', '.join(terms)}) = {int(best[v])}")
    path_str = " -> ".join(names[u] for u in path)
    dp_lines.append(f"Optimal path: {path_str} (total {ans}).\nFinal answer: {ans}")

    # Render coordinates
    img, draw = new_canvas(theme)
    mode_label = "Minimum Latency Path" if mode == "min" else "Critical (Longest) Path"
    draw_title(draw, "Weighted Service Dependency DAG", f"Query: {mode_label} (START -> END)", theme)

    xs = [72, 236, 436, 600]
    coords: dict[int, tuple[float, float]] = {}
    for li, layer in enumerate(layers):
        k = len(layer)
        if k == 1:
            ys = [248.0]
        elif k == 2:
            ys = [162.0, 334.0]
        else:
            ys = [126.0, 248.0, 370.0]
        for u, y in zip(layer, ys):
            coords[u] = (float(xs[li]), y)

    node_r = 27.0 if not ood else 24.0

    # First pass: draw all edges and record their sampled curves
    edge_curves: list[tuple[tuple[int, int], int, str, list[tuple[float, float]]]] = []

    for (u, v), w in sorted(edges.items()):
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        u_li = next(i for i, lay in enumerate(layers) if u in lay)
        v_li = next(i for i, lay in enumerate(layers) if v in lay)
        is_skip = (v_li - u_li) > 1

        if is_skip:
            # Route skip edges cleanly in dedicated top/bottom outer corridors well clear of all intermediate nodes
            top_lane = (y0 + y1) / 2.0 <= 248.0
            if top_lane:
                corridor_y = 56.0 if u_li == 0 else 76.0
                p0 = (x0, y0 - node_r - 2)
                p1 = (x1, y1 - node_r - 3)
            else:
                corridor_y = 430.0 if u_li == 0 else 412.0
                p0 = (x0, y0 + node_r + 2)
                p1 = (x1, y1 + node_r + 3)
            color = theme.edge_accent
            poly = [p0, (x0, corridor_y), (x1, corridor_y), p1]
            draw_polyline_arrow(draw, poly, color, width=2.1, dashed=True)
            # Sample points along the horizontal corridor for clean badge placement
            pts = [(x0 + (x1 - x0) * (i / 24.0), corridor_y) for i in range(25)]
        else:
            dx, dy = x1 - x0, y1 - y0
            dist = math.hypot(dx, dy)
            ux, uy = dx / dist, dy / dist
            p0 = (x0 + ux * (node_r + 2), y0 + uy * (node_r + 2))
            p1 = (x1 - ux * (node_r + 3), y1 - uy * (node_r + 3))
            color = theme.edge
            curve = 0.0
            if abs(y0 - y1) > 80:
                curve = 14.0 if y0 < y1 else -14.0
            pts = draw_curved_arrow(draw, p0, p1, curve, color, width=2.2)
        edge_curves.append(((u, v), w, color, pts))

    # Second pass: place every weight badge on top of all edges, maximizing clearance from other edges & badges
    placed_badges: list[tuple[float, float]] = []
    for idx_e, ((u, v), w, color, pts) in enumerate(edge_curves):
        other_pts = [pt for j, (_, _, _, opts) in enumerate(edge_curves) if j != idx_e for pt in opts[::2]]
        best_pt = pts[len(pts) // 2]
        best_score = -1.0
        for idx_t in (12, 9, 15, 7, 17, 10, 14):
            cx_b, cy_b = pts[idx_t]
            d_badge = min((math.hypot(cx_b - px, cy_b - py) for px, py in placed_badges), default=999.0)
            d_edge = min((math.hypot(cx_b - ox, cy_b - oy) for ox, oy in other_pts), default=999.0)
            score = min(d_badge, d_edge * 1.4)
            if score > best_score:
                best_score = score
                best_pt = (cx_b, cy_b)
        placed_badges.append(best_pt)
        draw_badge(draw, best_pt[0], best_pt[1], str(w), theme, text_color=color, border_color=color, size=11)

    for u in range(n_nodes):
        cx, cy = coords[u]
        fill = theme.start_fill if u == 0 else (theme.end_fill if u == n_nodes - 1 else theme.node_fill)
        draw_circle_node(draw, cx, cy, node_r, fill, theme.node_border, double_ring=(u in (0, n_nodes - 1)))
        draw_centered_text(draw, cx, cy, names[u], theme.text, size=11 if len(names[u]) <= 3 else 9, mono=True)

    spec = {
        "ood": ood,
        "mode": mode,
        "layer_sizes": list(layer_sizes),
        "names": names,
        "edges": [[u, v, w] for (u, v), w in sorted(edges.items())],
    }
    q_phrase = (
        "minimum total path weight (shortest path cost)"
        if mode == "min"
        else "maximum total path weight (critical/longest path cost)"
    )
    prompt = (
        f"In the weighted directed acyclic graph shown, find the {q_phrase} from START to END "
        f"(following arrow directions only). Show your brief node-by-node calculation, then write the final integer "
        f"on the last line as: Final answer: <integer>"
    )
    return DiagramItem(
        item_id=f"dag_path_{'ood' if ood else 'id'}_{seed}",
        family="dag_path",
        seed=seed,
        ood=ood,
        theme=theme.name,
        prompt=prompt,
        answer=str(ans),
        trace="\n".join(dp_lines),
        spec_hash=_spec_hash("dag_path", spec),
        image=finalize_canvas(img),
        metadata={"mode": mode, "n_nodes": n_nodes, "n_edges": len(edges)},
    )


# ---------------------------------------------------------------------------
# 3. FSM: Labeled finite state machine execution
# ---------------------------------------------------------------------------
_ID_FSM_STATES = ("S0", "S1", "S2", "S3", "S4")
_OOD_FSM_STATES = ("IDLE", "INIT", "SYNC", "EXEC", "WAIT", "DONE")


def generate_fsm(seed: int, *, ood: bool = False) -> DiagramItem:
    rng = random.Random(seed)
    theme = _pick_theme(rng, ood)

    if not ood:
        n_states = 5
        states = list(_ID_FSM_STATES)
        alphabet = ("0", "1")
        tape_len = rng.randint(5, 6)
    else:
        n_states = 6
        states = list(_OOD_FSM_STATES)
        alphabet = ("A", "B")
        tape_len = rng.randint(6, 7)

    # Deterministic DFA: every (state, sym) has exactly one target; avoid cluttered double-edges where possible
    transitions: dict[tuple[int, str], int] = {}
    for u in range(n_states):
        choices = list(range(n_states))
        rng.shuffle(choices)
        # Allow occasional self-loop (prob 0.25) on first symbol only
        targets = []
        for sym_i, sym in enumerate(alphabet):
            if sym_i == 0 and rng.random() < 0.22:
                tgt = u
            else:
                pool = [c for c in choices if c != u and c not in targets]
                tgt = pool[0]
            targets.append(tgt)
            transitions[(u, sym)] = tgt

    start_idx = rng.randrange(n_states)
    tape = [rng.choice(alphabet) for _ in range(tape_len)]

    cur = start_idx
    trace_lines = [f"Start at state {states[cur]}. Input sequence: {', '.join(tape)}."]
    for step_i, sym in enumerate(tape, start=1):
        nxt = transitions[(cur, sym)]
        trace_lines.append(f"Step {step_i}: {states[cur]} --({sym})--> {states[nxt]}")
        cur = nxt
    ans = states[cur]
    trace_lines.append(f"Final answer: {ans}")

    # Render states on a clean wide ellipse
    img, draw = new_canvas(theme)
    draw_title(
        draw,
        "Finite State Machine",
        f"Start: {states[start_idx]} | Input: {' '.join(tape)}",
        theme,
    )

    cx0, cy0 = WIDTH / 2.0, HEIGHT / 2.0 + 18.0
    rx, ry = 216.0, 134.0
    node_r = 29.0 if not ood else 27.0
    coords: dict[int, tuple[float, float]] = {}
    for i in range(n_states):
        ang = -math.pi / 2 + 2 * math.pi * i / n_states
        coords[i] = (cx0 + rx * math.cos(ang), cy0 + ry * math.sin(ang))

    # Draw edges grouped by (u, v)
    pair_syms: dict[tuple[int, int], list[str]] = {}
    for (u, sym), v in transitions.items():
        pair_syms.setdefault((u, v), []).append(sym)

    fsm_edges: list[tuple[str, str, list[tuple[float, float]], tuple[float, float] | None]] = []
    for (u, v), syms in sorted(pair_syms.items()):
        label = ",".join(sorted(syms))
        color = theme.edge_yes if syms == [alphabet[0]] else (theme.edge_no if syms == [alphabet[1]] else theme.edge_accent)
        x0, y0 = coords[u]
        if u == v:
            ang = math.atan2(y0 - cy0, x0 - cx0)
            p_start = (x0 + math.cos(ang - 0.45) * node_r, y0 + math.sin(ang - 0.45) * node_r)
            p_end = (x0 + math.cos(ang + 0.45) * node_r, y0 + math.sin(ang + 0.45) * node_r)
            mid = (x0 + math.cos(ang) * (node_r + 36), y0 + math.sin(ang) * (node_r + 36))
            pts = []
            for k in range(21):
                t = k / 20.0
                om = 1.0 - t
                px = om * om * p_start[0] + 2 * om * t * mid[0] + t * t * p_end[0]
                py = om * om * p_start[1] + 2 * om * t * mid[1] + t * t * p_end[1]
                pts.append((px, py))
            draw.line([(px * SS, py * SS) for px, py in pts], fill=color, width=max(2, int(2.2 * SS)), joint="curve")
            a_end = math.atan2(p_end[1] - mid[1], p_end[0] - mid[0])
            draw_arrowhead(draw, p_end[0], p_end[1], a_end, color)
            bx = x0 + math.cos(ang) * (node_r + 30)
            by = y0 + math.sin(ang) * (node_r + 30)
            fsm_edges.append((label, color, pts, (bx, by)))
            continue

        x1, y1 = coords[v]
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        has_rev = (v, u) in pair_syms
        perp_x, perp_y = -uy, ux
        sep = 8.0 if has_rev else 0.0
        p0 = (x0 + ux * (node_r + 2) + perp_x * sep, y0 + uy * (node_r + 2) + perp_y * sep)
        p1 = (x1 - ux * (node_r + 3) + perp_x * sep, y1 - uy * (node_r + 3) + perp_y * sep)
        curve = 30.0 if has_rev else 14.0
        pts = draw_curved_arrow(draw, p0, p1, curve, color, width=2.2)
        fsm_edges.append((label, color, pts, None))

    # Draw all FSM transition badges on top of all edges with collision avoidance
    placed_badges: list[tuple[float, float]] = []
    for idx_e, (label, color, pts, fixed_pt) in enumerate(fsm_edges):
        if fixed_pt is not None:
            bx, by = fixed_pt
        else:
            other_pts = [pt for j, (_, _, opts, _) in enumerate(fsm_edges) if j != idx_e for pt in opts[::2]]
            best_pt = pts[len(pts) // 2]
            best_score = -1.0
            for idx_t in (12, 9, 15, 7, 17, 10, 14):
                cx_b, cy_b = pts[idx_t]
                d_badge = min((math.hypot(cx_b - px, cy_b - py) for px, py in placed_badges), default=999.0)
                d_edge = min((math.hypot(cx_b - ox, cy_b - oy) for ox, oy in other_pts), default=999.0)
                score = min(d_badge, d_edge * 1.35)
                if score > best_score:
                    best_score = score
                    best_pt = (cx_b, cy_b)
            bx, by = best_pt
        placed_badges.append((bx, by))
        draw_badge(draw, bx, by, label, theme, text_color=color, border_color=color, size=10)

    # Draw start marker arrow pointing into start_idx from outside
    sx, sy = coords[start_idx]
    ang_s = math.atan2(sy - cy0, sx - cx0)
    tail = (sx + math.cos(ang_s) * (node_r + 36), sy + math.sin(ang_s) * (node_r + 36))
    head = (sx + math.cos(ang_s) * (node_r + 3), sy + math.sin(ang_s) * (node_r + 3))
    draw_polyline_arrow(draw, [tail, head], theme.edge_accent, width=2.6)

    for i, name in enumerate(states):
        cx, cy = coords[i]
        fill = theme.start_fill if i == start_idx else theme.node_fill
        draw_circle_node(draw, cx, cy, node_r, fill, theme.node_border, double_ring=(i == start_idx))
        draw_centered_text(draw, cx, cy, name, theme.text, size=11 if len(name) <= 3 else 9, mono=True)

    spec = {
        "ood": ood,
        "states": states,
        "start": start_idx,
        "tape": tape,
        "transitions": {f"{states[u]}:{sym}": states[v] for (u, sym), v in sorted(transitions.items())},
    }
    prompt = (
        f"Trace the finite state machine shown in the image. Starting at state {states[start_idx]} "
        f"(marked with a double ring), follow the directed transitions for the input sequence "
        f"{', '.join(tape)} in order. Show each transition step briefly, then give the final state name on the "
        f"last line as: Final answer: <state>"
    )
    return DiagramItem(
        item_id=f"fsm_{'ood' if ood else 'id'}_{seed}",
        family="fsm",
        seed=seed,
        ood=ood,
        theme=theme.name,
        prompt=prompt,
        answer=ans,
        trace="\n".join(trace_lines),
        spec_hash=_spec_hash("fsm", spec),
        image=finalize_canvas(img),
        metadata={"n_states": n_states, "tape_len": tape_len},
    )


# ---------------------------------------------------------------------------
# 4. CIRCUIT: Multi-layer digital logic gate evaluation (3-bit output Y2Y1Y0)
# ---------------------------------------------------------------------------
_GATE_TYPES = ("AND", "OR", "XOR", "NAND", "NOR")


def _eval_gate(kind: str, a: int, b: int) -> int:
    if kind == "AND":
        return a & b
    if kind == "OR":
        return a | b
    if kind == "XOR":
        return a ^ b
    if kind == "NAND":
        return 1 - (a & b)
    if kind == "NOR":
        return 1 - (a | b)
    raise ValueError(kind)


def _draw_gate(draw, cx: float, cy: float, w: float, h: float, label: str, gate_id: str, theme: Theme) -> None:
    has_bubble = label in ("NAND", "NOR")
    body_w = w - (10 if has_bubble else 0)
    x0 = cx - w / 2
    y0 = cy - h / 2
    x1 = x0 + body_w
    y1 = cy + h / 2
    draw.rounded_rectangle(
        [x0 * SS, y0 * SS, x1 * SS, y1 * SS],
        radius=12 * SS if label in ("AND", "NAND") else 6 * SS,
        fill=theme.node_fill,
        outline=theme.node_border,
        width=max(2, int(2.2 * SS)),
    )
    if has_bubble:
        br = 5.0
        bx = x1 + br
        draw.ellipse(
            [(bx - br) * SS, (cy - br) * SS, (bx + br) * SS, (cy + br) * SS],
            fill=theme.node_fill,
            outline=theme.node_border,
            width=max(2, int(2.0 * SS)),
        )
    draw_centered_text(draw, x0 + body_w / 2, cy, f"{gate_id}\n{label}", theme.text, size=10, mono=True)


def generate_circuit(seed: int, *, ood: bool = False) -> DiagramItem:
    rng = random.Random(seed)
    theme = _pick_theme(rng, ood)

    # 4 inputs: A, B, C, D
    in_names = ("A", "B", "C", "D")
    in_vals = {name: rng.randint(0, 1) for name in in_names}

    # Layer 1: 3 gates (G1, G2, G3) wired from pairs of distinct inputs
    # Layer 2 (ID: 3 output gates Y2, Y1, Y0; OOD: 3 middle gates M1, M2, M3 + 3 output gates Y2, Y1, Y0!)
    n_layers = 2 if not ood else 3
    gates: list[list[dict[str, Any]]] = []
    values: dict[str, int] = dict(in_vals)
    trace_lines = [f"Inputs: {', '.join(f'{k}={in_vals[k]}' for k in in_names)}."]

    prev_names = list(in_names)
    for li in range(n_layers):
        layer_gates = []
        if li == 0:
            prefix = "G"
            g_names = ["G1", "G2", "G3"]
        elif li == n_layers - 1:
            g_names = ["Y2", "Y1", "Y0"]
        else:
            g_names = ["M1", "M2", "M3"]

        for gi, gname in enumerate(g_names):
            # Pick 2 distinct sources from prev_names (and on layer > 0 occasionally tap an input for cross-layer fan-in)
            pool = list(prev_names)
            if li > 0 and rng.random() < 0.3:
                pool.append(rng.choice(in_names))
            pool = list(dict.fromkeys(pool))
            src1, src2 = rng.sample(pool, 2)
            kind = rng.choice(_GATE_TYPES)
            val = _eval_gate(kind, values[src1], values[src2])
            values[gname] = val
            layer_gates.append({"name": gname, "kind": kind, "in1": src1, "in2": src2, "val": val})
            trace_lines.append(f"{gname} = {kind}({src1}={values[src1]}, {src2}={values[src2]}) = {val}")
        gates.append(layer_gates)
        prev_names = g_names

    ans = f"{values['Y2']}{values['Y1']}{values['Y0']}"
    trace_lines.append(f"Output bits Y2Y1Y0 = {ans}.\nFinal answer: {ans}")

    # Render circuit
    img, draw = new_canvas(theme)
    draw_title(
        draw,
        "Combinational Logic Circuit" if not ood else "3-Stage Combinational Logic Circuit",
        " ".join(f"{k}={in_vals[k]}" for k in in_names),
        theme,
    )

    in_x = 58.0
    # Guarantee every input y and gate output y is separated by >= 14px from every gate input pin y!
    in_ys = [82.0, 182.0, 284.0, 386.0]
    out_pins: dict[str, tuple[float, float]] = {}
    for name, y in zip(in_names, in_ys):
        out_pins[name] = (in_x + 28.0, y)

    if not ood:
        layer_xs = [258.0, 486.0]
        gate_w, gate_h = 84.0, 56.0
        out_x = 612.0
    else:
        layer_xs = [208.0, 368.0, 526.0]
        gate_w, gate_h = 74.0, 52.0
        out_x = 626.0
    gate_ys = [122.0, 236.0, 350.0]

    # Precompute gate positions and pins
    gate_pos: dict[str, tuple[float, float]] = {}
    for li, layer in enumerate(gates):
        gx = layer_xs[li]
        for gi, g in enumerate(layer):
            gy = gate_ys[gi]
            gate_pos[g["name"]] = (gx, gy)
            out_pins[g["name"]] = (gx + gate_w / 2.0, gy)

    # Draw wires with distinct per-source colors and clean staggered vertical bus x-positions!
    src_color: dict[str, str] = {}
    palette = theme.wire_palette
    for idx_k, key in enumerate([*in_names, *[g["name"] for lay in gates for g in lay]]):
        src_color[key] = palette[idx_k % len(palette)]

    for li, layer in enumerate(gates):
        gx = layer_xs[li]
        # Allocate 6 distinct bus x channels between prev column and gx
        left_x = in_x + 36.0 if li == 0 else layer_xs[li - 1] + gate_w / 2.0 + 10.0
        right_x = gx - gate_w / 2.0 - 12.0
        n_slots = len(layer) * 2
        slot_idx = 0
        # Track fanout tap points on each source's horizontal trunk so T-junctions connect solidly
        net_taps: dict[str, list[tuple[float, float]]] = {}
        for gi, g in enumerate(layer):
            gy = gate_ys[gi]
            for pin_i, src_name in enumerate((g["in1"], g["in2"])):
                sx, sy = out_pins[src_name]
                ty = gy - 14.0 if pin_i == 0 else gy + 14.0
                tx = gx - gate_w / 2.0
                frac = (slot_idx + 1) / (n_slots + 1)
                bx = left_x + frac * (right_x - left_x)
                slot_idx += 1
                col = src_color[src_name]
                if sx < left_x - 20:
                    gutter_y = 54.0 + (gi * 9.0) if sy < 236 else 418.0 - (gi * 9.0)
                    pts = [(sx, sy), (sx + 10.0, sy), (sx + 10.0, gutter_y), (bx, gutter_y), (bx, ty), (tx, ty)]
                    net_taps.setdefault(src_name, []).append((sx + 10.0, sy))
                else:
                    pts = [(sx, sy), (bx, sy), (bx, ty), (tx, ty)]
                    net_taps.setdefault(src_name, []).append((bx, sy))
                draw_polyline_arrow(draw, pts, col, width=2.1, halo_color=theme.bg)
                r = 3.2 * SS
                draw.ellipse([sx * SS - r, sy * SS - r, sx * SS + r, sy * SS + r], fill=col)
        # Re-connect same-net T-junctions with solid solder dots so fanout never looks broken
        for src_name, taps in net_taps.items():
            if len(taps) > 1:
                col = src_color[src_name]
                r = 3.6 * SS
                for tx_j, ty_j in taps[:-1]:
                    draw.ellipse([tx_j * SS - r, ty_j * SS - r, tx_j * SS + r, ty_j * SS + r], fill=col)

    # Draw output wires and output boxes
    for gi, g in enumerate(gates[-1]):
        sx, sy = out_pins[g["name"]]
        draw_polyline_arrow(draw, [(sx, sy), (out_x - 24.0, sy)], src_color[g["name"]], width=2.2)
        draw_rounded_box(draw, out_x, sy, 46, 36, theme.end_fill, theme.node_border, radius=8)
        draw_centered_text(draw, out_x, sy, g["name"], theme.text, size=12, mono=True)

    # Draw input pills
    for name, y in zip(in_names, in_ys):
        draw_rounded_box(draw, in_x, y, 56, 36, theme.start_fill, theme.node_border, radius=10)
        draw_centered_text(draw, in_x, y, f"{name}={in_vals[name]}", theme.text, size=12, mono=True)

    # Draw gates on top of wire joints
    for layer in gates:
        for g in layer:
            gx, gy = gate_pos[g["name"]]
            _draw_gate(draw, gx, gy, gate_w, gate_h, g["kind"], g["name"], theme)

    spec = {
        "ood": ood,
        "inputs": in_vals,
        "layers": [[{k: g[k] for k in ("name", "kind", "in1", "in2")} for g in lay] for lay in gates],
    }
    prompt = (
        f"Evaluate the digital logic circuit in the image for inputs "
        f"{', '.join(f'{k}={in_vals[k]}' for k in in_names)}. "
        f"Compute each gate output layer by layer, then give the 3-bit binary output Y2Y1Y0 on the last line as: "
        f"Final answer: <3 bits>"
    )
    return DiagramItem(
        item_id=f"circuit_{'ood' if ood else 'id'}_{seed}",
        family="circuit",
        seed=seed,
        ood=ood,
        theme=theme.name,
        prompt=prompt,
        answer=ans,
        trace="\n".join(trace_lines),
        spec_hash=_spec_hash("circuit", spec),
        image=finalize_canvas(img),
        metadata={"n_layers": n_layers, "n_gates": sum(len(l) for l in gates)},
    )


def generate_item(family: str, seed: int, *, ood: bool = False) -> DiagramItem:
    if family == "flowchart":
        return generate_flowchart(seed, ood=ood)
    if family == "dag_path":
        return generate_dag_path(seed, ood=ood)
    if family == "fsm":
        return generate_fsm(seed, ood=ood)
    if family == "circuit":
        return generate_circuit(seed, ood=ood)
    raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
