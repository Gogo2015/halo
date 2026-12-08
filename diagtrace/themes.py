"""Visual themes and cross-platform font loading for diagtrace diagrams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from PIL import ImageFont


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    grid: str
    node_fill: str
    node_alt_fill: str
    start_fill: str
    end_fill: str
    decision_fill: str
    node_border: str
    text: str
    muted_text: str
    edge: str
    edge_yes: str
    edge_no: str
    edge_accent: str
    badge_bg: str
    badge_border: str
    wire_palette: tuple[str, ...]
    is_ood: bool = False


TRAIN_THEMES: tuple[Theme, ...] = (
    Theme(
        name="light_slate",
        bg="#F8FAFC",
        grid="#E2E8F0",
        node_fill="#FFFFFF",
        node_alt_fill="#F1F5F9",
        start_fill="#DCFCE7",
        end_fill="#DBEAFE",
        decision_fill="#FEF3C7",
        node_border="#1E293B",
        text="#0F172A",
        muted_text="#475569",
        edge="#334155",
        edge_yes="#15803D",
        edge_no="#B91C1C",
        edge_accent="#1D4ED8",
        badge_bg="#FFFFFF",
        badge_border="#64748B",
        wire_palette=("#1D4ED8", "#0F766E", "#7C3AED", "#D97706", "#BE123C", "#0284C7", "#4D7C0F"),
    ),
    Theme(
        name="blueprint_soft",
        bg="#EFF6FF",
        grid="#DBEAFE",
        node_fill="#FFFFFF",
        node_alt_fill="#E0F2FE",
        start_fill="#D1FAE5",
        end_fill="#E0E7FF",
        decision_fill="#FEF9C3",
        node_border="#1E3A8A",
        text="#0F172A",
        muted_text="#3B82F6",
        edge="#1E40AF",
        edge_yes="#047857",
        edge_no="#DC2626",
        edge_accent="#4338CA",
        badge_bg="#FFFFFF",
        badge_border="#3B82F6",
        wire_palette=("#1E40AF", "#0369A1", "#6D28D9", "#047857", "#DC2626", "#C2410C", "#0F766E"),
    ),
    Theme(
        name="paper_warm",
        bg="#FAF8F3",
        grid="#E7E2D5",
        node_fill="#FFFDF9",
        node_alt_fill="#F3EFE6",
        start_fill="#E2F4E5",
        end_fill="#E7ECFA",
        decision_fill="#FDECC8",
        node_border="#292524",
        text="#1C1917",
        muted_text="#57534E",
        edge="#44403C",
        edge_yes="#166534",
        edge_no="#991B1B",
        edge_accent="#9A3412",
        badge_bg="#FFFDF9",
        badge_border="#78716C",
        wire_palette=("#B91C1C", "#15803D", "#1D4ED8", "#7E22CE", "#0F766E", "#C2410C", "#0369A1"),
    ),
)

OOD_THEMES: tuple[Theme, ...] = (
    Theme(
        name="dark_mode",
        bg="#0F172A",
        grid="#1E293B",
        node_fill="#1E293B",
        node_alt_fill="#334155",
        start_fill="#14532D",
        end_fill="#1E3A8A",
        decision_fill="#713F12",
        node_border="#E2E8F0",
        text="#F8FAFC",
        muted_text="#94A3B8",
        edge="#CBD5E1",
        edge_yes="#4ADE80",
        edge_no="#F87171",
        edge_accent="#38BDF8",
        badge_bg="#0F172A",
        badge_border="#94A3B8",
        wire_palette=("#38BDF8", "#4ADE80", "#FACC15", "#F472B6", "#C084FC", "#FB923C"),
        is_ood=True,
    ),
    Theme(
        name="high_contrast_mono",
        bg="#FFFFFF",
        grid="#F4F4F5",
        node_fill="#FFFFFF",
        node_alt_fill="#F4F4F5",
        start_fill="#E4E4E7",
        end_fill="#E4E4E7",
        decision_fill="#FAFAFA",
        node_border="#000000",
        text="#000000",
        muted_text="#3F3F46",
        edge="#000000",
        edge_yes="#000000",
        edge_no="#27272A",
        edge_accent="#000000",
        badge_bg="#FFFFFF",
        badge_border="#000000",
        wire_palette=("#000000", "#18181B", "#27272A", "#3F3F46", "#000000", "#18181B"),
        is_ood=True,
    ),
)

ALL_THEMES: dict[str, Theme] = {t.name: t for t in (*TRAIN_THEMES, *OOD_THEMES)}

_REGULAR_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
)
_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
)
_MONO_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "C:/Windows/Fonts/consolab.ttf",
    "C:/Windows/Fonts/consola.ttf",
)


def _find_font(candidates: tuple[str, ...]) -> str | None:
    for path in candidates:
        if Path(path).is_file():
            return path
    return None


_FONT_CACHE: dict[tuple[str, int], ImageFont.ImageFont] = {}


def load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.ImageFont:
    kind = "mono" if mono else ("bold" if bold else "regular")
    key = (kind, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = _MONO_CANDIDATES if mono else (_BOLD_CANDIDATES if bold else _REGULAR_CANDIDATES)
    path = _find_font(candidates)
    if path is not None:
        font = ImageFont.truetype(path, size=size)
    else:
        font = ImageFont.load_default(size=size)
    _FONT_CACHE[key] = font
    return font
