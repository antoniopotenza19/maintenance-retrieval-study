"""Blueprint drawing kit: white linework on blue, lettered in Archivo.

Standard library only. ``archivo.json`` holds a Latin subset of Archivo (SIL Open
Font License 1.1, see OFL.txt) with its advance widths; the font is embedded in
every SVG, so a sheet looks the same wherever it is opened.

Line weights: THICK for outlines, MED for secondary edges, THIN for axes,
dimensions and hatching. Text height ``h`` is the height of the capitals.
"""
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

BLUE = "#12427F"
THICK, MED, THIN = 2.1, 1.3, 0.8
AXIS, HIDDEN = "14 3 2 3", "6 4"
_F = json.loads((Path(__file__).resolve().parent / "archivo.json").read_text(encoding="utf-8"))
CAP = _F["cap"]


def text_width(s, h, b=False):
    m = _F["bold" if b else "text"]
    return sum(m.get(c, 0.58) for c in str(s)) * h / CAP


def polar(cx, cy, r, a):
    return cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))


class Sheet:
    def __init__(self, w, h, label):
        self.w, self.h, self.label = w, h, label
        self.p, self.clips, self.faces = [], [], set()

    def add(self, s):
        self.p.append(s)

    # ---------------------------------------------------------------- strokes
    def path(self, d, w=MED, dash=None, fill="none", extra=""):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="{fill}" stroke-width="{w}"{ds}{extra}/>')

    def line(self, x1, y1, x2, y2, w=MED, dash=None):
        self.path(f"M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}", w, dash)

    def poly(self, pts, w=MED, close=False, fill="none", dash=None):
        self.path("M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + ("Z" if close else ""), w, dash, fill)

    def rect(self, x, y, w, h, lw=MED, fill="none", dash=None):
        self.path(f"M{x:.1f} {y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}Z", lw, dash, fill)

    def circle(self, x, y, r, w=MED, fill="none", dash=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke-width="{w}"{ds}/>')

    def dot(self, x, y, r=2.6):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#fff" stroke="none"/>')

    def head(self, x, y, ang, size=9):
        a = math.radians(ang)
        q = [(x, y)] + [(x - size * math.cos(a + d), y - size * math.sin(a + d)) for d in (0.3, -0.3)]
        self.add('<path d="M' + "L".join(f"{u:.1f} {v:.1f}" for u, v in q) + 'Z" fill="#fff" stroke="none"/>')

    def arrow(self, pts, w=MED, dash=None, both=False):
        """Polyline with a filled head at the end (and at the start when ``both``)."""
        pts = list(pts)

        def tip(a, b):
            ang = math.atan2(b[1] - a[1], b[0] - a[0])
            self.head(*b, math.degrees(ang))
            return b[0] - 6 * math.cos(ang), b[1] - 6 * math.sin(ang)

        end = tip(pts[-2], pts[-1])
        if both:
            pts[0] = tip(pts[1], pts[0])
        self.poly(pts[:-1] + [end], w, dash=dash)

    def arc_arrow(self, cx, cy, r, a0, a1, w=MED):
        (x0, y0), (x1, y1), cw = polar(cx, cy, r, a0), polar(cx, cy, r, a1), a1 > a0
        self.path(f"M{x0:.1f} {y0:.1f}A{r} {r} 0 {int(abs(a1 - a0) > 180)} {int(cw)} {x1:.1f} {y1:.1f}", w)
        turn = math.degrees(4.5 / r)
        self.head(x1, y1, a1 + (90 - turn if cw else turn - 90))

    def hatch(self, pts, step=6, w=0.7, slope=1):
        i = len(self.clips)
        d = "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        self.clips.append(f'<clipPath id="h{i}"><path d="M{d}Z"/></clipPath>')
        xs, ys = [q[0] for q in pts], [q[1] for q in pts]
        y0, y1, rise = min(ys), max(ys), max(ys) - min(ys)
        d, k = "", min(xs) - rise
        while k < max(xs):
            d += f"M{k:.1f} {y1:.1f}l{rise:.1f} {-rise:.1f}" if slope > 0 else f"M{k:.1f} {y0:.1f}l{rise:.1f} {rise:.1f}"
            k += step
        self.path(d, w, extra=f' clip-path="url(#h{i})"')

    def hatch_rect(self, x, y, w, h, step=6, lw=0.7, slope=1):
        self.hatch([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], step, lw, slope)

    # -------------------------------------------------------------- lettering
    def text(self, x, y, s, h=9.0, anchor="start", b=False, rot=0, mask=False, sub=False, fill="#fff"):
        """One line of text on baseline ``y``. With ``sub``, "_x" sets x as a subscript."""
        s = str(s)
        self.faces.add("bold" if b else "text")
        if mask:
            w = text_width(s, h, b)
            x0 = x - {"start": 0, "middle": w / 2, "end": w}[anchor]
            self.add(f'<rect x="{x0 - 3:.1f}" y="{y - h - 3:.1f}" width="{w + 6:.1f}" height="{h + 6:.1f}" fill="{BLUE}" stroke="none"/>')
        body = escape(s)
        if sub:
            out, i = "", 0
            while i < len(s):
                if s[i] == "_" and i + 1 < len(s):
                    d = h * 0.3
                    out += f'<tspan font-size="{h / CAP * 0.72:.1f}" dy="{d:.1f}">{escape(s[i + 1])}</tspan><tspan dy="{-d:.1f}">&#8203;</tspan>'
                    i += 2
                else:
                    out += escape(s[i])
                    i += 1
            body = out
        a = f' text-anchor="{anchor}"' if anchor != "start" else ""
        c = ' class="b"' if b else ""
        r = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot else ""
        f = f' fill="{fill}"' if fill != "#fff" else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{h / CAP:.1f}"{c}{a}{f}{r}>{body}</text>')

    def lines(self, x, y, rows, h=8.4, gap=16, **kw):
        for i, r in enumerate(rows):
            self.text(x, y + i * gap, r, h, **kw)

    # ------------------------------------------------------------------ parts
    def box(self, x, y, w, h, title, rows=(), align="middle", lw=THICK, double=False, dash=None, th=9.2, rh=8, sub=False):
        self.rect(x, y, w, h, lw, BLUE, dash)
        if double:
            self.rect(x + 4, y + 4, w - 8, h - 8, THIN)
        gap = rh + 6
        top = y + (h - (th + len(rows) * gap)) / 2 + th
        tx = x + w / 2 if align == "middle" else x + 16
        self.text(tx, top, title, th, align, True, sub=sub)
        for i, r in enumerate(rows):
            self.text(tx, top + (i + 1) * gap, r, rh, align, sub=sub)

    def diamond(self, x, y, label="", rx=28, ry=24, h=11):
        self.poly([(x, y - ry), (x + rx, y), (x, y + ry), (x - rx, y)], THICK, True, BLUE)
        if label:
            self.text(x, y + h / 2, label, h, "middle", True, sub="_" in label)

    def tank(self, x, y, w, h, title, rows=()):
        """Vessel with dished ends, used for stores."""
        e = 13
        self.path(f"M{x} {y + e}Q{x + w / 2} {y - e} {x + w} {y + e}V{y + h - e}Q{x + w / 2} {y + h + e} {x} {y + h - e}Z", THICK, fill=BLUE)
        self.line(x, y + e, x + w, y + e, MED)
        self.line(x, y + h - e, x + w, y + h - e, MED)
        top = y + h / 2 - len(rows) * 7 + 4
        self.text(x + w / 2, top, title, 9.2, "middle", True)
        self.lines(x + w / 2, top + 15, rows, 8, 14, anchor="middle")

    def balloon(self, x, y, n, tx=None, ty=None, r=11):
        if tx is not None:
            a = math.atan2(ty - y, tx - x)
            self.line(x + r * math.cos(a), y + r * math.sin(a), tx, ty, THIN)
            self.dot(tx, ty, 2.2)
        self.circle(x, y, r, MED, BLUE)
        self.text(x, y + 4.4, n, 8.8, "middle", True)

    def dim(self, x0, x1, y, label, h=8, ext=None):
        """Horizontal dimension; ``ext`` draws extension lines from that y."""
        for x in (x0, x1):
            if ext is not None:
                self.line(x, ext, x, y + (5 if y > ext else -5), THIN)
        self.arrow([(x0, y), (x1, y)], THIN, both=True)
        if label:
            self.text((x0 + x1) / 2, y + h / 2, label, h, "middle", mask=True)

    def table(self, x, y, widths, rows, head=None, rh=26, h=8.4, bold=(0,)):
        """Ruled parts list. Returns the y of its lower edge."""
        w, y0 = sum(widths), y
        if head:
            cx = x
            for c, t in zip(widths, head):
                self.text(cx + 10, y + rh / 2 + 3.6, t, 7.6)
                cx += c
            y += rh
            self.line(x, y, x + w, y, THICK)
        for i, r in enumerate(rows):
            n = max(len(c) if isinstance(c, (list, tuple)) else 1 for c in r)
            hh, cx = rh + (n - 1) * 15, x
            for j, (c, t) in enumerate(zip(widths, r)):
                for k, l in enumerate(t if isinstance(t, (list, tuple)) else (t,)):
                    self.text(cx + 10, y + rh / 2 + h / 2 + k * 15, l, h, b=j in bold)
                cx += c
            y += hh
            if i < len(rows) - 1:
                self.line(x, y, x + w, y, THIN)
        self.rect(x, y0, w, y - y0, THICK)
        cx = x
        for c in widths[:-1]:
            cx += c
            self.line(cx, y0, cx, y, THIN)
        return y

    # -------------------------------------------------------- sheet furniture
    def border(self, inset=20):
        self.rect(8, 8, self.w - 16, self.h - 16, THIN)
        self.rect(inset, inset, self.w - 2 * inset, self.h - 2 * inset, THICK)

    def frame(self, project, title, fig):
        w, h = self.w, self.h
        self.border(24)
        nx, ny = round(w / 125), max(2, round(h / 125))
        for i in range(nx):
            x = 24 + (w - 48) * (i + 0.5) / nx
            for y in (19, h - 13):
                self.text(x, y, i + 1, 6.2, "middle")
            if i:
                x = 24 + (w - 48) * i / nx
                self.line(x, 8, x, 24, THIN)
                self.line(x, h - 24, x, h - 8, THIN)
        for j in range(ny):
            y = 24 + (h - 48) * (j + 0.5) / ny
            for x in (16, w - 16):
                self.text(x, y + 3, "ABCDEFGH"[j], 6.2, "middle")
            if j:
                y = 24 + (h - 48) * j / ny
                self.line(8, y, 24, y, THIN)
                self.line(w - 24, y, w - 8, y, THIN)
        tw, fw = max(text_width(title, 10, True), text_width(project, 7.4)) + 30, 60
        x, y = w - 24 - tw - fw, h - 68
        self.path(f"M{x:.1f} {h - 24}V{y}H{w - 24}M{w - 24 - fw} {y}V{h - 24}", MED, fill="none")
        self.text(x + 14, y + 16, project, 7.4)
        self.text(x + 14, y + 34, title, 10, b=True)
        self.text(w - 24 - fw / 2, y + 16, "Fig.", 7.4, "middle")
        self.text(w - 24 - fw / 2, y + 35, fig, 11.5, "middle", True)

    def save(self, path):
        faces = "".join(
            f"@font-face{{font-family:A{k[0]};src:url(data:font/woff2;base64,{_F['font'][k]}) format('woff2')}}" for k in sorted(self.faces))
        label = escape(self.label, {'"': "&quot;"})
        w, h = self.w, self.h
        full = f'<rect width="{w}" height="{h}" fill='
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{label}">\n'
            f"<title>{label}</title>\n<style>{faces}"
            "text{font-family:At,Arial,sans-serif;fill:#fff;stroke:none}text[fill]{fill:" + BLUE + "}.b{font-family:Ab,Arial,sans-serif}</style>\n"
            '<defs><pattern id="m" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0H0V20" fill="none" stroke="#fff" stroke-opacity=".07"/></pattern>'
            '<pattern id="M" width="100" height="100" patternUnits="userSpaceOnUse"><path d="M100 0H0V100" fill="none" stroke="#fff" stroke-opacity=".1"/></pattern>'
            + "".join(self.clips) + f'</defs>\n{full}"{BLUE}"/>{full}"url(#m)"/>{full}"url(#M)"/>\n<g stroke="#fff">\n'
            + "\n".join(self.p) + "\n</g>\n</svg>\n", encoding="utf-8", newline="\n")
