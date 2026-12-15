import sqlite3

import numpy as np
import pytest

from benchmarks.kernel_report import reduce, union_ns
from benchmarks.sanitize_trace import sanitize
from experiments.cuda.projection import inputs
from experiments.routes import counts


def test_gpu_intersections():
    assert union_ns([(10, 25), (11, 19), (23, 29), (30, 31)]) == 20
    with pytest.raises(ValueError):
        union_ns([(3, 1)])


def test_fake_sqlite_export(tmp_path):
    p = tmp_path / "trace.sqlite"
    with sqlite3.connect(p) as db:
        db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start integer, end integer, shortName integer);
        CREATE TABLE StringIds (id integer,value text);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start integer, end integer);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10,30,1),(20,40,2),(50,75,1);
        INSERT INTO StringIds VALUES (1,'flash_attn_vec'),(2,'mul_mat_vec_q');
        INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (12,38),(46,51);
        """)
    got = reduce(p)
    assert got["span_ns"] == 65
    assert got["busy_ns"] == 59
    assert got["kernel_busy_ns"] == 55
    assert got["sum_activity_ns"] == 96
    assert got["categories_ns"] == {"attention": 45, "mmvq": 20, "cuda_copy": 31}


def test_per_layer_route_counts():
    routes = np.array([[[0, 1], [0, 2]], [[0, 1], [2, 4]]], dtype=np.uint8)
    total, distinct = counts(routes)
    assert total == 8
    assert list(distinct) == [2, 3]


def test_activity_export_preserves_math_and_excludes_unrelated_metadata(tmp_path):
    p = tmp_path / "source.sqlite"
    out = tmp_path / "activity.sqlite"
    with sqlite3.connect(p) as db:
        db.executescript("""
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER, shortName INTEGER,
          demangledName INTEGER, gridX INTEGER, gridY INTEGER, gridZ INTEGER, blockX INTEGER,
          blockY INTEGER, blockZ INTEGER, globalPid INTEGER);
        CREATE TABLE Environment(name TEXT);
        CREATE TABLE StringIds(id INTEGER, value TEXT);
        INSERT INTO Environment VALUES ('private process information');
        INSERT INTO StringIds VALUES (1,'example_kernel'),(2,'private unrelated string');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (20,40,1,1,1,1,1,128,1,1,234);
        """)
    receipt = sanitize(p, out)
    assert receipt["symbols"] == 1 and receipt["busy_ns"] == 20
    assert reduce(p) == reduce(out)
    assert b"private" not in out.read_bytes() and b"globalPid" not in out.read_bytes()
    with pytest.raises(FileExistsError):
        sanitize(p, out)


def test_q6_centering_all_four_byte_inputs():
    # Check every 24-bit tuple of four independent unsigned six-bit codes.
    # Keep one byte fixed per iteration to bound scratch storage.
    x = np.arange(64**3, dtype=np.uint32)
    lo = (x & 63) | (((x >> 6) & 63) << 8) | (((x >> 12) & 63) << 16)
    for top in range(64):
        codes = lo | np.uint32(top << 24)
        actual = (codes + np.uint32(0x60606060)) ^ np.uint32(0x80808080)
        expected = codes.view(np.int8) - np.int8(32)
        assert np.array_equal(actual.view(np.int8), expected)


@pytest.mark.parametrize("kind", ["q4_K", "q5_K", "q6_K", "q8_0"])
def test_inputs_are_reproducible(kind):
    w, x = inputs(kind, 256, 8, 2, 112)
    assert x.nbytes == 2 * 256 // 32 * 36
    same = inputs(kind, 256, 8, 2, 112)
    assert np.array_equal(w, same[0]) and np.array_equal(x, same[1])
    with pytest.raises(ValueError):
        inputs(kind, 257, 8, 2, 112)


def test_packed_nibbles_with_every_finite_binary16_scale():
    # Model both CUDA unpack formulas independently of the compiler.
    # Include signed zero, subnormals and both extreme finite scales.
    halves = np.arange(65536, dtype=np.uint16).view(np.float16)
    scales = halves[np.isfinite(halves)].astype(np.float32)
    assert len(scales) == 63488
    digits = np.arange(16, dtype=np.uint32)
    converted = (digits | 0x4B000000).view(np.float32) - np.float32(8388616)
    packed = ((digits * 0x01010101 + 0x78787878) ^ 0x80808080).view(np.int8).reshape(-1, 4)
    expected = digits.astype(np.float32) - 8
    for candidate in (converted, *packed.T):
        np.testing.assert_array_equal(candidate, expected)
        actual = scales[:, None] * candidate
        reference = scales[:, None] * expected
        np.testing.assert_array_equal(actual.view(np.uint32), reference.view(np.uint32))
