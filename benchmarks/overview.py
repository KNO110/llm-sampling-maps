"""Build the README diagrams directly from the reviewed maps and paired timings."""

import argparse
import html
import json
from itertools import product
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


def grid_failures(check):
    """Project the full HumanEval/76 follow-up only where top-p cannot change a grade."""
    m = SamplingMap.open(ROOT / "examples/power.lsmap")
    require(m.complete and len(m.answers) == 12, "expected the complete /76 map")
    temperature, top_p, min_p = m.domain.axes
    failed = []
    for box in m.regions:
        grade = m.answers[box[-1] - 1]["verdict"]
        require(grade in ("pass", "fail"), "missing verdict")
        if grade == "fail":
            require(box[2:4] == (0, top_p.size), "cannot project away top-p")
            failed.append(box)
    share = sum(m.domain.measure(box) for box in failed)
    require(f"{float(share):.2%}" == "8.04%", "unexpected failure volume")
    counts = []
    for width in (3, 5, 9):
        axes = [
            [a + (b - a) * i / (width - 1) for i in range(width)]
            for a, b in ((0.5995, 0.6005), (0.94995, 0.95005), (0, 0.02))
        ]
        counts.append(sum(m.lookup(*p)["verdict"] == "fail" for p in product(*axes)))
    require(counts == [0, 10, 54], "grid result changed")
    fig = Figure(
        360,
        "What the 27-point grid missed",
        "HumanEval/76, Nanbeige, seed 71. Each dot represents three top-p values. "
        "All dots pass. The orange region between them produces code that fails to compile.",
    )
    fig.text(28, 36, "HumanEval/76   ·   Nanbeige4.3-3B   ·   Seed 71", 19, INK, 700)
    fig.text(890, 36, "3 top-p values per dot   ·   0.94995 – 0.95005", 15, MUTED, 550, "end")
    fig.rect(28, 52, 864, 1, "#dae4ef", 0)
    left, bottom, w, h = 91, 274, 455, 180
    fig.text(27, 79, "Min-p", 15, MUTED, 650)
    fig.rect(left, bottom - h, w, h, "#e1f4ee", 0)
    for t0, t1, _, _, m0, m1, _ in failed:
        # Map the clipped rounding cells, not the number of float encodings.
        x = left + w * float(temperature.measure(0, t0))
        y = bottom - h * float(min_p.measure(0, m1))
        fig.rect(
            x,
            y,
            w * float(temperature.measure(t0, t1)),
            h * float(min_p.measure(m0, m1)),
            "#ffbf9f",
            0,
        )
    for i, (t, m_val) in enumerate(zip(("0.5995", "0.6", "0.6005"), ("0", "0.01", "0.02"))):
        x, y = left + i * w / 2, bottom - i * h / 2
        fig.rect(x - 0.5, bottom - h, 1, h, "#adcac7", 0)
        fig.rect(left, y - 0.5, w, 1, "#adcac7", 0)
        fig.text(x, bottom + 26, t, 15, MUTED, 500, "middle")
        fig.text(left - 16, y + 5, m_val, 15, MUTED, 500, "end")
    for i, j in product(range(3), repeat=2):
        fig.body.append(
            f'<circle cx="{left + i * w / 2}" cy="{bottom - j * h / 2}" r="6.5" '
            f'fill="{INK}" stroke="#fff" stroke-width="2"/>'
        )
    fig.text(173, 126, "Fail", 17, "#8a310f", 700, "middle")
    fig.text(434, 236, "Pass", 17, GREEN, 700, "middle")
    fig.text(left + w / 2, 330, "Temperature", 16, INK, 650, "middle")
    fig.rect(592, 76, 1, 249, "#dae4ef", 0)
    fig.text(629, 113, f"{float(share):.2%}", 36, RED, 750)
    fig.text(629, 141, "of the parameter range produces", 15, INK)
    fig.text(629, 163, "invalid Python syntax.", 15, INK)
    fig.text(629, 209, "Grid size", 15, MUTED, 650)
    fig.text(889, 209, "Failing settings", 15, MUTED, 650, "end")
    for i, (side, count) in enumerate(zip((3, 5, 9), counts)):
        y = 242 + 36 * i
        fig.rect(629, y - 23, 260, 1, "#dae4ef", 0)
        fig.text(629, y, f"{side} × {side} × {side}", 16)
        fig.text(889, y, f"{count} / {side**3}", 16, RED if count else GREEN, 700, "end")
    fig.save("grid-failures.svg", check)


def branch(check):
    """Recover the first full-domain split and group terminal lengths by token ID."""
    m = SamplingMap.open(ROOT / "examples/rotation.lsmap")
    require(m.complete and all(a["stop"] == "eog" for a in m.answers), "incomplete outputs")
    fork = next(i for i, ids in enumerate(zip(*(a["ids"] for a in m.answers))) if len(set(ids)) > 1)
    groups = {}
    for lo, hi, _, _, _, _, label in m.regions:
        a = m.answers[label - 1]
        bounds, labels = groups.setdefault(a["ids"][fork], ([], {}))
        bounds.append((lo, hi))
        labels[label] = len(a["ids"])
    ordered = sorted(groups.items(), key=lambda item: min(item[1][0]))
    require(len(ordered) == 2 and fork == 2050, "unexpected first split")
    low, high = m.domain.spec()["temperature"]["range"]
    n = high - low + 1
    mid = max(hi for _, hi in ordered[0][1][0])
    # Each temperature belongs to exactly one child for all top-p and min-p.
    require(
        n == 16778
        and mid == 10723
        and [t for t, _ in ordered] == [11, 283]
        and min(lo for lo, _ in ordered[1][1][0]) == mid
        and len(m.answers) == 7
        and len(m.regions) == 11
        and m.metadata["stats"]["nodes"] == 32942,
        "map geometry changed",
    )
    controls = json.loads((DATA / "extensions/refq154.json").read_bytes())["controls"]
    grids = [row for row in controls if row["method"] == "grid"]
    require(
        sorted((r["points"], r["prefixes"]) for r in grids)
        == [(27, 24658), (125, 32942), (729, 32942)]
        and all(r["verdict"]["distance"] == "1/2" for r in grids)
        and m.stability()["verdict"]["upper_exact"] == "377/839",
        "grid and map comparison changed",
    )
    fig = Figure(
        312,
        "How a complete map branches",
        "Qwen4 on HumanEval/154. All settings share 2,050 tokens. Two temperature intervals "
        "select different next tokens. Later splits produce seven complete outputs.",
    )
    fig.text(28, 35, "Shared prefix", 18, INK, 700)
    fig.text(330, 35, "First split by temperature", 18, INK, 700)
    fig.text(663, 35, "Final lengths in tokens", 18, INK, 700)
    fig.rect(28, 52, 864, 1, "#dae4ef", 0)
    fig.rect(27, 119, 210, 78, "#eef3fa", 10)
    fig.text(132, 150, f"{fork:,} tokens", 22, INK, 700, "middle")
    fig.text(132, 176, "All settings agree", 15, MUTED, 500, "middle")
    fig.rect(237, 156.5, 28, 3, "#6384ad", 0)
    for i, (token, (_, labels)) in enumerate(ordered):
        color, fill = [(BLUE, "#eaf2ff"), (GREEN, "#e5f6f1")][i]
        count = (mid, n - mid)[i]
        y = (103, 210)[i]
        fig.body.append(
            f'<path d="M265 158 C293 158 283 {y} 329 {y}" fill="none" stroke="{color}" stroke-width="3"/>'
        )
        fig.rect(329, y - 36, 241, 72, fill, 10)
        fig.text(449, y - 4, f"{count:,} temperatures", 18, color, 700, "middle")
        fig.text(449, y + 20, f"Next token ID {token}", 15, MUTED, 500, "middle")
        for j, length in enumerate(sorted(labels.values())):
            cy = y + (j - (len(labels) - 1) / 2) * 24
            fig.body.append(
                f'<path d="M570 {y} C615 {y} 610 {cy} 651 {cy}" fill="none" stroke="{color}" stroke-width="1.7"/>'
            )
            fig.rect(663, cy - 6, round(length / 93, 2), 12, color)
            fig.text(890, cy + 5, f"{length:,}", 15, INK, 600, "end")
    fig.body.append(
        '<circle cx="265" cy="158" r="5" fill="#375779" stroke="white" stroke-width="2"/>'
    )
    fig.rect(28, 270, 864, 1, "#dae4ef", 0)
    fig.text(28, 296, "Qwen4-35B-A3B   ·   HumanEval/154   ·   Seed 137", 15, MUTED)
    fig.text(890, 296, "11 regions   ·   7 complete outputs", 15, INK, 650, "end")
    fig.save("shared-prefix.svg", check)


def timings(check):
    def read(name):
        return json.loads((DATA / (name + ".json")).read_bytes())

    cases = [
        ("Qwen4", 154, "refq154", "faster6q154"),
        ("Nanbeige", 38, "refbox38", "dense72"),
        ("Nanbeige", 76, "ref76", "fast76a"),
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
    grid_failures(options.check)
    branch(options.check)
    timings(options.check)
