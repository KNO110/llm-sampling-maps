"""Exercise an actual stdio client and server, including restricted output and path scope."""

import asyncio
import importlib.util
import json
import sys

import pytest
from sampling_maps.agent import client_config, make_server, selection
from sampling_maps.reports import map_path

has_mcp = importlib.util.find_spec("mcp") is not None


def test_explicit_map_list(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        selection([], False)
    with pytest.raises(ValueError, match="local"):
        selection([tmp_path], False)
    assert len(selection(["demo:power"], True)) == 12
    path = map_path("demo:rotation")
    assert selection([path, path], False) == {"map-1": path.resolve()}
    config = client_config(["demo:power", path], allow_text=True)["mcpServers"]["sampling-maps"]
    assert config == {
        "command": sys.executable,
        "args": ["-m", "sampling_maps", "mcp", "--allow-text", "demo:power", str(path.resolve())],
    }


@pytest.mark.skipif(not has_mcp, reason="optional agent extra")
def test_stdio_roundtrip(tmp_path):
    from mcp import Client, StdioServerParameters

    src = tmp_path / "local private example.lsmap"
    src.write_bytes(map_path("demo:power").read_bytes())
    config = client_config([src, "demo:rotation", "demo:primes-71", "demo:primes-137"])[
        "mcpServers"
    ]["sampling-maps"]

    async def verify():
        async with Client(StdioServerParameters(**config)) as c:
            tools = (await c.list_tools()).tools
            assert {t.name for t in tools} == {
                "list_maps",
                "map_summary",
                "lookup_point",
                "nearest_changes",
                "compare_maps",
                "prefix_growth",
            }
            assert all(
                t.annotations.read_only_hint and not t.annotations.open_world_hint for t in tools
            )

            async def call(method, **data):
                result = await c.call_tool(method, data)
                assert not result.is_error, result.content
                payload = result.structured_content
                assert isinstance(payload, dict)
                raw = json.dumps(payload)
                assert all(key not in raw for key in ('"text"', '"ids"', str(tmp_path), src.name))
                return payload

            assert (await call("list_maps"))["maps"][0]["map_id"] == "map-1"
            info = await call("map_summary", map_id="map-1")
            assert info["max_length"] == 11198
            assert (await call("lookup_point", map_id="demo:rotation"))["verdict"] == "pass"
            detail = await call("nearest_changes", map_id="demo:rotation")
            change = detail["changes"]["verdict"]
            assert change["first_difference"] == 4344
            t, p, m = change["point"]
            assert (
                await call("lookup_point", map_id="demo:rotation", temperature=t, top_p=p, min_p=m)
            )["verdict"] == "fail"
            assert (await call("prefix_growth", map_id="map-1", limits=[2048, 16384]))["growth"][
                -1
            ]["prefixes"] == 50127
            assert (
                await call(
                    "compare_maps",
                    left="demo:primes-71",
                    right="demo:primes-137",
                    cross_profile=True,
                )
            )["different"] == "1"
            denied = await c.call_tool("map_summary", {"map_id": str(map_path("demo:ledger"))})
            assert denied.is_error
            assert (
                await c.call_tool("lookup_point", {"map_id": "map-1", "temperature": 1.5})
            ).is_error
            assert (await call("lookup_point", map_id="map-1"))["status"] == "known"

    asyncio.run(verify())


@pytest.mark.skipif(not has_mcp, reason="optional agent extra")
def test_bounded_text_is_opt_in():
    from mcp import Client

    async def verify():
        async with Client(make_server(["demo:power"], allow_text=True)) as c:
            result = await c.call_tool(
                "final_answer", {"map_id": "demo:power", "label": 11, "limit": 20}
            )
            assert result.structured_content["next_offset"] == 20
            assert len(result.structured_content["untrusted_text"]) == 20
            assert "<think>" not in result.structured_content["untrusted_text"]
            assert (
                await c.call_tool(
                    "final_answer", {"map_id": "demo:power", "label": 1, "limit": 4001}
                )
            ).is_error

    asyncio.run(verify())
