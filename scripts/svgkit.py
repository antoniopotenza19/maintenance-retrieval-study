"""Minimal SVG drawing helpers in the visual style of the README figures.

Dark slate background, a small amber kicker above a white title, outlined
panels and a restrained accent palette. Only the standard library is used.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

FONT = "Inter, 'Segoe UI', -apple-system, BlinkMacSystemFont, Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace"
AMBER = "#E2B076"
BLUE = "#79AFC4"
GREEN = "#8DBE9B"
RED = "#D98A74"
GREY = "#87A2AF"
LINE = "#2B4A59"
WHITE = "#FFFFFF"
TEXT = "#D5E1E7"
MUTED = "#9BB0BB"


class Svg:
    def __init__(self, width: int, height: int, label: str):
        self.w, self.h, self.label = width, height, label
        self.parts: List[str] = []

    # ------------------------------------------------------------------ frame
    def background(self, kicker: str, title: str) -> "Svg":
        self.parts.append(f'<rect width="{self.w}" height="{self.h}" rx="18" fill="url(#bg)"/>')
        self.parts.append(f'<rect width="{self.w}" height="{self.h}" rx="18" fill="url(#dots)"/>')
        self.parts.append(f'<rect x="32" y="30" width="22" height="3" rx="1.5" fill="{AMBER}"/>')
        self.text(64, 36, kicker.upper(), size=11.5, weight=700, fill=AMBER, spacing=1.6)
        self.text(32, 66, title, size=19, weight=700, fill=WHITE)
        return self

    # ------------------------------------------------------------------ primitives
    def text(self, x, y, s, size=13.0, weight=400, fill=TEXT, anchor="start", spacing=0.0, mono=False, italic=False):
        fam = MONO if mono else FONT
        extra = f' letter-spacing="{spacing}"' if spacing else ""
        style = ' font-style="italic"' if italic else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}"{extra}{style}>{escape(str(s))}</text>'
        )

    def lines(self, x, y, rows: Sequence[str], size=13.0, gap=18.0, **kw):
        for i, row in enumerate(rows):
            self.text(x, y + i * gap, row, size=size, **kw)

    def panel(self, x, y, w, h, stroke=LINE, fill=WHITE, opacity=0.025, rx=14, width=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
            f'fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{width}"{d}/>'
        )

    def chip(self, x, y, w, h, color, label, size=12.0, filled=0.14):
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" fill="{color}" '
            f'fill-opacity="{filled}" stroke="{color}" stroke-width="1.1"/>'
        )
        self.text(x + w / 2, y + h / 2 + size * 0.36, label, size=size, weight=600, fill=color, anchor="middle")

    def arrow(self, x1, y1, x2, y2, color=BLUE, width=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"'
            f' marker-end="url(#a-{color[1:]})"{d}/>'
        )

    def path(self, d, color=BLUE, width=1.6, fill="none", arrow=False, dash=None, opacity=1.0):
        m = f' marker-end="url(#a-{color[1:]})"' if arrow else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<path d="{d}" stroke="{color}" stroke-width="{width}" fill="{fill}" stroke-opacity="{opacity}"{m}{ds}/>'
        )

    def circle(self, cx, cy, r, color, fill=None, opacity=1.0, width=1.4):
        f = fill or color
        self.parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{f}" fill-opacity="{opacity}" stroke="{color}" stroke-width="{width}"/>'
        )

    def rect(self, x, y, w, h, color, opacity=1.0, rx=2):
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" fill="{color}" fill-opacity="{opacity}"/>'
        )

    def line(self, x1, y1, x2, y2, color=LINE, width=1.0, dash=None, opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" stroke-opacity="{opacity}"{d}/>'
        )

    # ------------------------------------------------------------------ output
    def render(self) -> str:
        markers = "".join(
            f'<marker id="a-{c[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="{c}"/></marker>'
            for c in (BLUE, AMBER, GREY, RED, GREEN)
        )
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
            f'role="img" aria-label="{escape(self.label)}">\n<title>{escape(self.label)}</title>\n<defs>\n'
            '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#12293A"/>'
            '<stop offset="1" stop-color="#1C3542"/></linearGradient>\n'
            '<pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="1.5" cy="1.5" r="1" '
            'fill="#FFFFFF" fill-opacity="0.045"/></pattern>\n'
            f"{markers}\n</defs>\n"
        )
        return head + "\n".join(self.parts) + "\n</svg>\n"

    def save(self, path) -> None:
        from pathlib import Path

        Path(path).write_text(self.render(), encoding="utf-8")
