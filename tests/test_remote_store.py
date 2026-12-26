"""LanceDBStore's binary read path, run over a local LanceDB table (the same table API, no server)."""

import lancedb
import pyarrow as pa
import pytest
from lancedb.table import LanceTable
from zarr.abc.store import RangeByteRequest
from zarr.core.buffer import default_buffer_prototype

from lance_zarr import LanceDBStore

VALUES = {"a": b"alpha", "b": b"bravo", "it's": b"quoted", "empty": b""}


@pytest.fixture
def takes(tmp_path, monkeypatch) -> list[list[int]]:
    """A local table standing in for the served one; collects the row IDs of every take."""
    db = lancedb.connect(tmp_path)
    db.create_table("t", pa.table({"key": list(VALUES), "value": pa.array(list(VALUES.values()), pa.large_binary())}))
    monkeypatch.setattr(lancedb, "connect", lambda *_, **__: db)
    calls: list[list[int]] = []
    take = LanceTable.take_row_ids
    monkeypatch.setattr(LanceTable, "take_row_ids", lambda self, ids: calls.append(ids) or take(self, ids))
    return calls


async def _get(store: LanceDBStore, *requests):
    got = await store.get_partial_values(default_buffer_prototype(), requests)
    return [None if b is None else b.to_bytes() for b in got]


async def test_index_lookup_first_read_is_one_request(takes) -> None:
    store = LanceDBStore("t", database="d", host="h", api_key="k", key_lookup="index")
    requests = [("b", None), ("a", RangeByteRequest(1, 3)), ("it's", None), ("empty", None), ("nope", None)]
    expected = [b"bravo", b"lp", b"quoted", b"", None]
    assert await _get(store, *requests) == expected
    assert (store.key_lookups, len(takes)) == (1, 0)
    assert await _get(store, *requests) == expected
    assert (store.key_lookups, len(takes)) == (1, 1)


async def test_index_lookup_mixes_cached_and_new_keys(takes) -> None:
    store = LanceDBStore("t", database="d", host="h", api_key="k", key_lookup="index")
    assert await store.exists("a")
    assert await _get(store, ("b", None), ("a", None)) == [b"bravo", b"alpha"]
    assert store.key_lookups == 2
    assert [len(ids) for ids in takes] == [1]


async def test_map_lookup_reads_by_row_id(takes) -> None:
    store = LanceDBStore("t", database="d", host="h", api_key="k")
    assert await _get(store, ("b", None), ("a", None), ("nope", None)) == [b"bravo", b"alpha", None]
    assert (store.key_lookups, len(takes)) == (0, 1)
