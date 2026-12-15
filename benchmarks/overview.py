"""Build the README diagrams directly from the reviewed maps and paired timings."""

import argparse
import html
import json
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.storage import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/compute"
INK = "#162e4b"
MUTED = "#49617c"
BLUE = "#205fc8"
GREEN = "#087664"
RED = "#af422a"


class Figure:
    def __init__(self, height, title, description):
        self.body = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{height}" '
                f'viewBox="0 0 920 {height}" role="img" aria-labelledby="title description">'
            ),
            f'<title id="title">{title}</title><desc id="description">{description}</desc>',
            (
                f'<rect x=".5" y=".5" width="919" height="{height - 1}" rx="15" '
                'fill="#fff" stroke="#dbe4ef"/>'
            ),
            '<g font-family="system-ui,Arial,sans-serif">',
        ]

    def text(self, x, y, string, size=16, color=INK, bold=500, align="start"):
        self.body.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
            f'font-weight="{bold}" fill="{color}">{html.escape(str(string))}</text>'
        )

    def rect(self, x, y, width, height, color, radius=4):
        self.body.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="{radius}" fill="{color}"/>'
        )

    def save(self, name, check):
        out = ROOT / "docs" / name
        body = "\n".join([*self.body, "</g></svg>", ""])
        if check:
            require(out.read_text(encoding="utf-8") == body, f"Regenerate {name}")
        else:
            out.write_text(body, encoding="utf-8", newline="\n")


def branch(check):
    m = SamplingMap.open(ROOT / "examples/power.lsmap")
    a = m.lookup()
    nearest = m.stability()["verdict"]
    b = m.lookup(*nearest["point"])
    shift = nearest["first_difference"]
    require(
        nearest["status"] == "exact"
        and a["ids"][:shift] == b["ids"][:shift]
        and a["ids"][shift] != b["ids"][shift]
        and (a["verdict"], b["verdict"]) == ("pass", "fail")
        and [x != y for x, y in zip(a["point"], b["point"], strict=True)] == [True, False, True]
        and m.lookup(b["point"][0], *a["point"][1:])["verdict"] == "pass"
        and m.lookup(*a["point"][:2], b["point"][2])["verdict"] == "pass",
        "wrong example pair",
    )
    fig = Figure(
        224,
        "Two settings, one shared beginning",
        f"Two outputs share {shift:,} tokens. A passes the tests. B has a syntax error.",
    )
    fig.text(28, 36, "One prompt, two sampling settings", 20, INK, 700)
    fig.text(
        890,
        35,
        f"HumanEval/76   ·   Nanbeige   ·   Seed {m.metadata['seed']}",
        15,
        MUTED,
        500,
        "end",
    )
    fig.rect(27, 95, 250, 80, "#ebf3ff", 10)
    fig.text(152, 126, f"{shift:,} shared tokens", 20, BLUE, 700, "middle")
    fig.text(152, 152, "Computed once", 15, MUTED, 500, "middle")
    fig.rect(277, 133.5, 27, 3, BLUE, 0)
    for row, (result, tag, status, ink, fill) in enumerate(
        [(a, "A", "Tests passed", GREEN, "#e8f7f3"), (b, "B", "Syntax error", RED, "#fff0ea")]
    ):
        y = 93 + 82 * row
        fig.body.append(
            f'<path d="M304 135 C338 135 328 {y} 366 {y} H389" '
            f'fill="none" stroke="{ink}" stroke-width="3"/>'
        )
        fig.rect(389, y - 31, 503, 62, fill, 10)
        fig.rect(403, y - 16, 32, 32, ink, 8)
        fig.text(419, y + 6, tag, 16, "white", 700, "middle")
        fig.text(451, y + 6, "Joint change" if row else "Reference", 15, MUTED)
        fig.text(573, y + 6, f"{len(result['ids']):,} tokens", 17, INK, 650)
        fig.text(873, y + 6, status, 16, ink, 700, "end")
    fig.body.append(
        '<circle cx="304" cy="135" r="6" fill="#205fc8" stroke="#fff" stroke-width="2"/>'
    )
    fig.save("shared-prefix.svg", check)


def timings(check):
    def read(name):
        return json.loads((DATA / (name + ".json")).read_bytes())

    cases = [
        ("Nanbeige", 76, "ref76", "fast76a"),
        ("Nanbeige", 38, "refbox38", "dense72"),
        ("Qwen4", 76, "refbox76", "pickervec"),
    ]
    fig = Figure(
        304,
        "Time to build and save a map on one RTX 4090",
        "Three paired trials. All bars use a common scale. Shorter bars take less time.",
    )
    fig.text(26, 36, "Map construction on one RTX 4090", 20, INK, 700)
    for x, label, color in [(543, "Single sequence", "#91a8c4"), (744, "Batched", BLUE)]:
        fig.rect(x, 23, 14, 14, color)
        fig.text(x + 22, 36, label, 15, MUTED)
    for i, (model, task, ref, trial) in enumerate(cases):
        a, b, receipt = read("trials/" + ref), read("trials/" + trial), read("verified/" + trial)
        require(
            a["digest"] == receipt["reference"]
            and b["digest"] == receipt["trial"]
            and a["nodes"] == b["nodes"] == receipt["prefixes"],
            "unmatched timing pair",
        )
        y = 99 + i * 78
        fig.rect(26, y - 40, 866, 1, "#e3eaf3", 0)
        fig.text(26, y - 3, model, 18, INK, 700)
        fig.text(26, y + 19, f"HumanEval/{task}", 15, MUTED)
        for t, offset, color in [(a["map_s"], -18, "#91a8c4"), (b["map_s"], 6, BLUE)]:
            require(0 < t <= 600, "rescale bars")
            width = round(t * 0.86, 2)
            fig.rect(185, y + offset, width, 14, color)
            fig.text(196 + width, y + offset + 12, f"{t:.2f} s", 15, INK)
        fig.text(890, y + 7, f"{a['map_s'] / b['map_s']:.2f}×", 23, BLUE, 700, "end")
    fig.save("build-times.svg", check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    branch(options.check)
    timings(options.check)
