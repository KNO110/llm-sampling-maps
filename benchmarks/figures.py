"""Regenerate compact SVG figures from checked measurements. No network assets."""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "research" / "data"
FONT = "system-ui,Arial,sans-serif"
BLUE = "#1765c2"
TEAL = "#00836c"
DARK = "#152840"
GRAY = "#50637b"
RULE = "#dce4ee"


class Chart:
    def __init__(self, width, height, title, description):
        self.body = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="name detail">',
            f'<title id="name">{html.escape(title)}</title><desc id="detail">{html.escape(description)}</desc>',
            f'<rect width="100%" height="100%" fill="white" rx="8"/><g font-family="{FONT}">',
        ]

    def label(self, x, y, text, size=14, color=GRAY, weight=450, align="start"):
        self.body.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{align}">{html.escape(str(text))}</text>'
        )

    def line(self, x, y, x2, y2, color=RULE, width=1):
        self.body.append(
            f'<path d="M{x:.2f},{y:.2f} L{x2:.2f},{y2:.2f}" stroke="{color}" stroke-width="{width}"/>'
        )

    def dot(self, x, y, color=BLUE):
        self.body.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" stroke="white" stroke-width="1" fill="{color}"/>'
        )

    def bar(self, x, y, w, color, h=20):
        self.body.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" rx="3" fill="{color}"/>'
        )

    def save(self, path):
        self.body.append("</g></svg>")
        path.write_text("\n".join(self.body) + "\n", encoding="utf-8")


def speed(data):
    c = Chart(
        1050,
        425,
        "Two sampling map experiments",
        "Left: paired grid buffer time divided by range time, with 95% task-bootstrap intervals. Right: time to answer the nearest opposite integer verdict on a different set of tasks.",
    )
    c.label(30, 40, "Identical grid queries", 21, DARK, 720)
    c.label(30, 68, "24 prompts · two repeats · Nanbeige4.3-3B", 14)
    c.label(30, 100, "Grouped point buffers / range partition time", 14, DARK, 550)
    c.line(535, 30, 535, 383)
    x = lambda v: 100 + v * 93
    for v in (0, 1, 2, 3):
        c.line(x(v), 119, x(v), 321, "#72869d" if v == 1 else RULE, 1.3 if v == 1 else 1)
        c.label(x(v), 342, str(v) + "×", 12, GRAY, 450, "middle")
    for j, key in enumerate(("3", "33", "129", "257")):
        row = data["strong"][key]
        y = 145 + j * 50
        c.label(30, y + 5, key + "³", 15, DARK, 650)
        lo, hi = map(x, row["ci"])
        c.line(lo, y, hi, y, BLUE, 3)
        c.line(lo, y - 6, lo, y + 6, BLUE, 2)
        c.line(hi, y - 6, hi, y + 6, BLUE, 2)
        c.dot(x(row["ratio"]), y)
        c.label(506, y + 5, f"{row['ratio']:.3f}×", 15, DARK, 650, "end")
    c.label(30, 374, "Whiskers show 95% task-clustered intervals.", 13)
    c.label(565, 40, "Nearest change of verdict", 21, DARK, 720)
    c.label(565, 68, "40 new GSM8K prompts · two seeds", 14)
    c.label(565, 100, "Total seconds across 80 matched queries", 14, DARK, 550)
    f = data["followup"]
    for i, (name, t) in enumerate(
        [
            ("Full map and query", f["full"]["a_s"]),
            ("Distance pruning", f["bound"]["a_s"]),
            ("Distance and prefix grading", f["full"]["b_s"]),
        ]
    ):
        y = 137 + i * 72
        color = TEAL if i == 2 else "#7196c2"
        c.label(565, y, name, 14, DARK, 600)
        c.bar(565, y + 10, t * 4.85, color)
        c.label(1005, y + 27, f"{t:.2f} s", 15, DARK, 650, "end")
    c.label(565, 374, "12 changes found, 68 cases unchanged across the box.", 13)
    c.line(30, 388, 1020, 388)
    c.label(
        30,
        411,
        "RTX 4090 · strict single-sequence inference · 16-token limit · model load and one-time calibration excluded",
        13,
    )
    c.save(ROOT / "docs" / "performance.svg")


def coverage():
    source = [json.loads(line) for line in (TABLES / "window-study.jsonl").read_text().splitlines()]
    c = Chart(
        930,
        350,
        "Exact rectangular coverage after partial traversal",
        "Average resolved, anchored volume as a percentage of the original numeric box in a retrospective reconstruction of 192 maps.",
    )
    c.label(28, 38, "Complete volume around the reference setting", 21, DARK, 720)
    c.label(
        28,
        66,
        "192 reconstructed maps · 24 prompts · zero volume assigned to an unresolved reference",
        14,
    )
    c.bar(30, 86, 13, BLUE, 13)
    c.label(51, 97, "Equal normalized radius", 13)
    c.bar(265, 86, 13, TEAL, 13)
    c.label(286, 97, "Independent faces, maximum volume", 13)
    for i, portion in enumerate([25, 50, 75]):
        rows = [r for r in source if r["fraction"] == portion]
        y = 127 + i * 64
        c.label(30, y + 21, f"{portion}% of prefixes", 14, DARK, 600)
        for j, key in enumerate(["radial", "optimized"]):
            v = 100 * sum(r[key] for r in rows) / len(rows)
            c.bar(173, y + j * 22, 6.85 * v, [BLUE, TEAL][j], 17)
            c.label(183 + 6.85 * v, y + 13 + j * 22, f"{v:.2f}%", 13, DARK, 600)
    c.line(30, 310, 900, 310)
    c.label(
        30,
        335,
        "Horizontal bars show mean geometric coverage. The work fractions count distinct prefixes, not GPU time.",
        13,
    )
    c.save(ROOT / "docs" / "coverage.svg")


if __name__ == "__main__":
    speed(json.loads((TABLES / "aggregate.json").read_text()))
    coverage()
