"""Build the portable preview using an explicit allowlist of public example assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from sampling_maps import SamplingMap, __version__
from sampling_maps.cli import html

ROOT = Path(__file__).resolve().parents[1]
GUIDE = """# LLM Sampling Maps

Open index.html in a current desktop browser. Both measured example maps are
embedded in this file. You can move the HTML alone to another computer.
No network connection, model files or server are required.

1. Choose Library to navigate between the two seeds. Select the comparison
   icon on a second row to overlay results at the same coordinates.
2. Select a region or type a parameter value. Arrow keys move one recorded
   value at a time. Use the scan icon next to Verdict to inspect a boundary.
3. Switch between 3D, 2D and 1D. A browser without WebGL2 can use the slice
   and interval views. Distances use the displayed map's original axis spans.
4. Choose Open map to inspect your own .lsmap files. Shift-select multiple
   files to open them in the library.

The example uses a fixed prompt and two different seeds. Each map is
conditional on the recorded model and numerical profile. A stable answer
can still be wrong. Treat model output as untrusted text.

Nikita Kotelevskyi (Kno110)
"""


def build(dest):
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"llm-sampling-maps-{__version__}-viewer.zip"
    pairs = [ROOT / "examples" / f"ratio-{s}.lsmap" for s in (71, 42)]
    m = [SamplingMap.open(f) for f in pairs]
    if not all(x.complete and x.metadata["mode"] == "strict" for x in m):
        raise ValueError("review the example maps")
    if len({json.dumps(x.domain.spec()) for x in m}) != 1:
        raise ValueError("example domains differ")
    page = html(pairs[0], dest / "llm-sampling-maps.html", pairs[1:])
    payload = page.read_bytes()
    if any(tag not in payload for tag in (b"embedded-collection", b"third-party-licenses")):
        raise RuntimeError("standalone page is missing assets")
    files = {
        "index.html": payload,
        "README.md": GUIDE.encode(),
        **{
            name: (ROOT / name).read_bytes()
            for name in ("LICENSE", "CITATION.cff", "THIRD_PARTY.md")
        },
        **{"examples/" + f.name: f.read_bytes() for f in pairs},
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
