import hashlib
import json
import sqlite3
from contextlib import closing

import pytest
from sampling_maps import Domain, MapBuilder, Synthetic

from benchmarks.verify_inventory import verify


def test_offline_inventory_includes_partial_maps_and_database(tmp_path):
    dest = tmp_path / "copy"
    dest.mkdir()
    m = MapBuilder(Synthetic(6), Domain([0.6, 0.9], 1, 0)).build("example", max_nodes=2)
    m.save(dest / "a.lsmap")
    with closing(sqlite3.connect(dest / "data.sqlite")) as db:
        db.execute("CREATE TABLE probe (value integer)")
        db.commit()
    items = {
        p.name: [p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()]
        for p in dest.iterdir()
    }
    manifest = tmp_path / "inventory.json"
    manifest.write_text(json.dumps(items))
    result = verify(dest, manifest)
    assert not result["errors"] and result["listed"] == 2
    assert result["partial_maps"] == result["databases"] == 1
    (dest / "a.lsmap").write_bytes(b"truncated")
    assert verify(dest, manifest)["errors"][0]["file"] == "a.lsmap"
    manifest.write_text(json.dumps({"../inventory.json": [0, ""]}))
    with pytest.raises(ValueError, match="inventory path"):
        verify(dest, manifest)
