"""Build a local comparison report linked to the measured maps in the gallery."""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

from sampling_maps import SamplingMap
from sampling_maps.backends import file_hash
from sampling_maps.storage import require

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/data/compute"

# One designated configuration per task and domain. Preserve all trials in
# the register so a reader can see slower runs and disqualifying differences.
EXAMPLES = (
    ("dense72", "HumanEval/38", "Enlarged box", "nanbeige-box38"),
    ("pickervec", "HumanEval/76", "Enlarged box", "qwen4-box76"),
    ("optledger", "Ledger", "27 points", "ledger"),
    ("shared4096", "Ledger", "27 points", "ledger4096"),
    ("speed2048", "Ledger", "27 points", "ledger2048"),
    ("api115", "HumanEval/115", "27 points", "he115"),
    ("shaped129", "HumanEval/129", "27 points", "qwen4-grid129"),
    ("shaped76", "HumanEval/76", "27 points", "qwen4-grid76"),
    ("faster6q154", "HumanEval/154", "Local box", "qwen4-he154"),
    ("fast76a", "HumanEval/76", "Local box", "he76-boundary"),
    ("triq76", "HumanEval/76", "Local box", "qwen4-he76"),
    ("fastfan129", "HumanEval/129", "20 points", "qwen4-fan129"),
    ("fastfan76", "HumanEval/76", "20 points", "qwen4-fan76"),
    ("fastfan38", "HumanEval/38", "Larger box", "nanbeige-fan38"),
)


def collect(folder: Path, maps: Path, graded: Path):
    results = json.loads((DATA / "throughput.json").read_bytes())["trials"]
    output = []
    for key, task, domain, name in EXAMPLES:
        rec = results.get(key)
        if not rec or rec["status"] != "matched":
            continue
        path = maps / (key + ".lsmap")
        dest = folder / (name + ".html")
        if not path.exists() or not dest.exists():
            continue
        ref = rec["reference"]
        ctrl, trial = [
            json.loads((DATA / "trials" / (tag + ".json")).read_bytes()) for tag in (ref, key)
        ]
        receipt = json.loads((DATA / "verified" / (key + ".json")).read_bytes())
        require(
            trial["digest"] == receipt["trial"] == file_hash(path)
            and trial["reference"] == ctrl["digest"] == receipt["reference"]
            and receipt["ordered_tree"] == rec["tree"],
            "wrong pairing",
        )
        m = SamplingMap.open(path)
        document = dest.read_text(encoding="utf-8")
        marker = '<script type="application/json" id="embedded-collection">'
        require(document.count(marker) == 1, "expected a paired HTML export")
        links = json.loads(document.split(marker, 1)[1].split("</script>", 1)[0])
        first = base64.b64decode(links[0][1], validate=True)
        second = base64.b64decode(links[1][1], validate=True)
        for data, tag, record in ((first, key, trial), (second, ref, ctrl)):
            linked = graded / f"{record['case']}-{record['mode']}-{tag}.lsmap"
            require(
                data == linked.read_bytes()
                and SamplingMap.open(linked).metadata["measurement"]["digest"] == record["digest"],
                "linked gallery does not start with the expected pair",
            )
        stats = m.metadata["stats"]
        require(
            m.complete
            and stats["nodes"] == receipt["prefixes"] == trial["nodes"]
            and len(m.answers) == receipt["leaves"] == trial["answers"]
            and str(m.domain.count) == receipt["points"],
            "unexpected map",
        )
        sequence = [stats["depths"][str(i)] for i in range(len(stats["depths"]))]
        require(sum(sequence) == trial["nodes"], "inconsistent prefix histogram")
        output.append(
            {
                "id": key,
                "control": ref,
                "name": task,
                "label": domain,
                "map": name + ".html",
                "family": "Qwen4-35B-A3B" if trial["case"].startswith("q4-") else "Nanbeige4.3-3B",
                "points": str(m.domain.count),
                "prefixes": trial["nodes"],
                "history": sequence,
                "cap": trial["limit"],
                "seed": trial["seed"],
                "answers": trial["answers"],
                "ended": sum(a["stop"] == "eog" for a in m.answers),
                "max": trial["max_output"],
                "gpu": trial["backend"]["peak_device_bytes"] / 2**30,
                "times": [[ctrl[k], trial[k]] for k in ("map_s", "total_s")],
                "tree": receipt["ordered_tree"],
            }
        )
    return output


def render(rows, folder):
    require(len(rows) > 0, "generate a local gallery first")
    template = (ROOT / "viewer/measurements.html").read_text(encoding="utf-8")
    # Private answers and prompts never enter this report.
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    content = template.replace("<!--TRIALS-->", payload)
    licenses = []
    for package, file, marker in [
        ("@fontsource-variable/manrope", "manrope-latin-wght-normal.woff2", "MANROPE"),
        ("@fontsource/ibm-plex-mono", "ibm-plex-mono-latin-500-normal.woff2", "PLEX"),
    ]:
        root = ROOT / "viewer/node_modules" / package
        text = (root / "LICENSE").read_text(encoding="utf-8")
        licenses.append(package + "\n" + text)
        encoded = base64.b64encode((root / "files" / file).read_bytes()).decode()
        content = content.replace("{{" + marker + "}}", encoded)
    content = content.replace("<!--LICENSES-->", "\n\n".join(licenses).replace("</", "<\\/"))
    require(
        not re.search(r"<(?:script|link)\b[^>]+(?:src|href)=['\"]http", content), "external asset"
    )
    page = folder / "results.html"
    page.write_text(content, encoding="utf-8")
    print(page, len(rows), page.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "out/collections")
    parser.add_argument("--maps", type=Path, default=ROOT / "runs/long/speed")
    parser.add_argument("--graded", type=Path, default=ROOT / "runs/graded/speed")
    args = parser.parse_args()
    render(collect(args.out, args.maps, args.graded), args.out)
