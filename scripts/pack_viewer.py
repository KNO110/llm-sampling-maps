"""Build the portable preview using an explicit allowlist of public example assets."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import zipfile
from pathlib import Path

from sampling_maps import SamplingMap, __version__
from sampling_maps.cli import save_page
from sampling_maps.storage import check_destination, require

ROOT = Path(__file__).resolve().parents[1]
GUIDE = """# LLM Sampling Maps

Open index.html in a current desktop browser. All 12 measured maps are
embedded in this file. You can move the HTML alone to another computer.
No network connection, model files or server are required.

1. Choose Examples, then Beyond a 27-point grid and Compare the programs.
   Switch between A and B to see where the generated code changes verdict.
2. Select a region or type a parameter value. Arrow keys move one recorded
   value at a time. Use the scan icon next to Verdict to inspect a boundary.
3. Switch between 3D, 2D and 1D. A browser without WebGL2 can use the slice
   and interval views. Distances use the displayed map's original axis spans.
4. Choose Open files to start a new collection. Press L for Library, then
   choose Open one or Compare two. Try a search such as seed:71 or tokens:>8000.

Use [ and ] to switch maps, A or V for answers or correctness, and ? for
the full keyboard guide. Drag the divider to widen the inspector.
Complete means every setting has a recorded response. EOG means the model
emitted an end token. Limit means generation stopped at the token cap.
Pass and Fail refer to the model answer under the recorded checker.
Results are specific to the recorded prompt, seed and numerical profile.
These runs include full model outputs. Treat generated code as untrusted text.

Nikita Kotelevskyi (Kno110)
"""


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"llm-sampling-maps-{__version__}-viewer.zip"
    payload = (ROOT / "viewer/dist/index.html").read_bytes()
    catalog = json.loads((ROOT / "examples/catalog.json").read_bytes())
    require(len(catalog) == 12, "review the example list")
    matched = re.findall(
        rb'<script id="lsm-examples" type="application/json">([^<]+)</script>', payload
    )
    require(
        len(matched) == 1 and b"third-party-licenses" in payload, "rebuild the standalone viewer"
    )
    require(
        b'id="embedded-collection"' not in payload and b'id="embedded-map"' not in payload,
        "unexpected embedded data",
    )
    entries = json.loads(matched[0])
    require(
        [name for name, _ in entries] == [key + ".lsmap" for key in catalog],
        "unexpected embedded map list",
    )
    for (name, encoded), record in zip(entries, catalog.values()):
        require(re.fullmatch(r"[a-z0-9-]+\.lsmap", name), "unexpected example name")
        path = ROOT / "examples" / name
        data = path.read_bytes()
        require(
            not path.is_symlink()
            and data == base64.b64decode(encoded, validate=True)
            and hashlib.sha256(data).hexdigest() == record["sha256"],
            "wrong map contents",
        )
        SamplingMap.open(path)
    save_page(check_destination(dest / "llm-sampling-maps.html", html=True), payload)
    files = {
        "index.html": payload,
        "README.md": GUIDE.encode(),
        **{
            name: (ROOT / name).read_bytes()
            for name in (
                "LICENSE",
                "CITATION.cff",
                "THIRD_PARTY.md",
                "examples/catalog.json",
                "licenses/human-eval.txt",
            )
        },
        **{"examples/" + name: base64.b64decode(data, validate=True) for name, data in entries},
    }
    listing = "".join(
        hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(files.items())
    )
    files["SHA256SUMS"] = listing.encode("ascii")
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(target) as archive:
        if set(archive.namelist()) != set(files) or any(
            archive.read(k) != v for k, v in files.items()
        ):
            raise RuntimeError("package contents changed")
    print(target.name, target.stat().st_size, hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "dist")
    build(p.parse_args().out)
