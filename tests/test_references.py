"""Reference tables over an existing sharded Zarr store (lance_zarr.references), in every offsets mode."""

from pathlib import Path

import lance
import numpy as np
import pytest
import zarr
from zarr.codecs import BloscCodec, BytesCodec, GzipCodec, ShardingCodec, TransposeCodec

from lance_zarr import LanceStore
from lance_zarr.references import SourceChangedError, reference_zarr, update_references

SHAPE, CHUNKS, SHARDS = (3, 2, 128, 128), (1, 2, 32, 32), (1, 2, 64, 64)


def _cube(t0: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(t0)
    base = np.kron(rng.integers(100, 5000, size=(n, 2, 8, 8)), np.ones((1, 1, 16, 16)))
    return (base + rng.integers(0, 50, size=(n, 2, 128, 128))).astype("uint16")


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "src.zarr"
    group = zarr.open_group(zarr.storage.LocalStore(root), mode="w")
    arr = group.create_array("reflectance", shape=SHAPE, chunks=CHUNKS, shards=SHARDS, dtype="uint16",
                             compressors=BloscCodec(cname="zstd", clevel=5, shuffle="shuffle"))
    arr[:] = _cube(0, SHAPE[0])
    group.create_array("mask", shape=(128, 128), chunks=(64, 64), dtype="uint8")[:] = 1  # unsharded
    return root


def _read(table: Path, **kw):
    store = LanceStore(str(table), read_only=True, **kw)
    group = zarr.open_group(store, mode="r")
    return group["reflectance"], group["mask"], store


@pytest.mark.parametrize("key_lookup", ["map", "index"])
@pytest.mark.parametrize("offsets", ["none", "per_chunk", "per_shard"])
def test_reads_equal_source(source: Path, tmp_path: Path, offsets: str, key_lookup: str) -> None:
    table = tmp_path / "ref.lance"
    reference_zarr(zarr.storage.LocalStore(source), source.as_uri(), str(table), offsets=offsets)
    expected = zarr.open_group(zarr.storage.LocalStore(source), mode="r")["reflectance"][:]
    arr, mask, store = _read(table, key_lookup=key_lookup)
    np.testing.assert_array_equal(arr[:], expected)
    np.testing.assert_array_equal(arr[1, :, 10:50, 70:90], expected[1, :, 10:50, 70:90])  # partial shards
    assert mask[:].min() == 1
    keys = set(lance.dataset(str(table)).to_table(columns=["key"]).column("key").to_pylist())
    if offsets == "per_chunk":
        assert "reflectance/c/0/0/3/3" in keys and arr.chunks == CHUNKS and arr.shards is None
    else:
        assert "reflectance/c/0/0/1/1" in keys and arr.shards == SHARDS
    if offsets == "per_shard":
        assert store.stats.shard_index_hits > 0  # zarr's index reads never reached the shard objects


@pytest.mark.parametrize("offsets", ["per_chunk", "per_shard"])
def test_append_then_update_keeps_old_version(source: Path, tmp_path: Path, offsets: str) -> None:
    table = tmp_path / "ref.lance"
    ds = reference_zarr(zarr.storage.LocalStore(source), source.as_uri(), str(table), offsets=offsets)
    before = ds.version
    src = zarr.open_group(zarr.storage.LocalStore(source), mode="a")["reflectance"]
    src.append(_cube(7, 1), axis=0)  # new shard objects, zarr.json rewritten in place
    stats = update_references(zarr.storage.LocalStore(source), str(table))
    assert stats["new_objects"] == (SHAPE[2] // SHARDS[2]) * (SHAPE[3] // SHARDS[3])
    latest, _, _ = _read(table)
    np.testing.assert_array_equal(latest[:], src[:])
    old, _, _ = _read(table, version=before)
    assert old.shape == SHAPE
    np.testing.assert_array_equal(old[:], src[: SHAPE[0]])


@pytest.mark.filterwarnings("ignore:Consolidated metadata")
@pytest.mark.parametrize("offsets", ["none", "per_chunk", "per_shard"])
def test_consolidated_source(tmp_path: Path, offsets: str) -> None:
    root, table = tmp_path / "src.zarr", tmp_path / "ref.lance"
    src_store = zarr.storage.LocalStore(root)
    src = zarr.open_group(src_store, mode="w").create_group("sub").create_array(
        "reflectance", shape=SHAPE, chunks=CHUNKS, shards=SHARDS, dtype="uint16")
    src[:] = _cube(0, SHAPE[0])
    for path in ("sub", None):
        zarr.consolidate_metadata(src_store, path=path)

    def check() -> None:
        store = LanceStore(str(table), read_only=True)
        for path, name in ((None, "sub/reflectance"), ("sub", "reflectance")):
            group = zarr.open_group(store, mode="r", path=path, use_consolidated=True)
            assert group[name].chunks == CHUNKS
            assert group[name].shards == (None if offsets == "per_chunk" else SHARDS)
            np.testing.assert_array_equal(group[name][:], src[:])

    reference_zarr(src_store, root.as_uri(), str(table), offsets=offsets)
    check()
    src.append(_cube(7, 1), axis=0)
    for path in ("sub", None):
        zarr.consolidate_metadata(src_store, path=path)
    update_references(src_store, str(table))
    check()


OUTER_CODECS = {"before": {"filters": [TransposeCodec(order=(1, 0))], "compressors": None},
                "after": {"filters": None, "compressors": [GzipCodec()]}}


def _outer_codec_array(root: Path, outer: str) -> np.ndarray:
    data = np.arange(64 * 64, dtype="uint16").reshape(64, 64)
    zarr.open_group(zarr.storage.LocalStore(root), mode="a").create_array(
        "outer", shape=data.shape, chunks=(32, 32), dtype="uint16",
        serializer=ShardingCodec(chunk_shape=(16, 16), codecs=[BytesCodec()]), **OUTER_CODECS[outer])[:] = data
    return data


@pytest.mark.filterwarnings("ignore:Combining a `sharding_indexed` codec")
@pytest.mark.parametrize("outer", OUTER_CODECS)
def test_codecs_outside_sharding(source: Path, tmp_path: Path, outer: str) -> None:
    src = zarr.storage.LocalStore(source)
    for offsets in ("per_chunk", "per_shard"):
        reference_zarr(src, source.as_uri(), str(tmp_path / f"grown_{offsets}.lance"), offsets=offsets)
    data = _outer_codec_array(source, outer)

    reference_zarr(src, source.as_uri(), str(tmp_path / "none.lance"), offsets="none")
    group = zarr.open_group(LanceStore(str(tmp_path / "none.lance"), read_only=True), mode="r")
    np.testing.assert_array_equal(group["outer"][:], data)

    for offsets in ("per_chunk", "per_shard"):
        with pytest.raises(ValueError, match="'outer'"):
            reference_zarr(src, source.as_uri(), str(tmp_path / f"new_{offsets}.lance"), offsets=offsets)
        assert not (tmp_path / f"new_{offsets}.lance").exists()
        grown = tmp_path / f"grown_{offsets}.lance"
        with pytest.raises(ValueError, match="'outer'"):
            update_references(src, str(grown))
        assert lance.dataset(str(grown)).version == 1


def test_update_refuses_in_place_rewrite(source: Path, tmp_path: Path) -> None:
    table = tmp_path / "ref.lance"
    reference_zarr(zarr.storage.LocalStore(source), source.as_uri(), str(table), offsets="per_chunk")
    src = zarr.open_group(zarr.storage.LocalStore(source), mode="a")["reflectance"]
    src[0] = _cube(99, 1)[0] * 2  # rewrites date 0's shards in place: their sizes change
    with pytest.raises(SourceChangedError):
        update_references(zarr.storage.LocalStore(source), str(table))
