"""Zarr stores that read and write Lance tables through a LanceDB Enterprise server.

The row layouts are the same as `LanceStore` (one row per Zarr key) and `LanceTensorStore`
(one chip per row), but every read is a REST take by row ID. The query node routes each take
to the plan executor that owns the data, so repeated reads come from the executor's page cache
instead of object storage.

Each store pins one table version when it opens, the given one or the latest, the way a Zarr
reader expects a fixed snapshot. Pinning also matters for speed: under the server's default strong
consistency, a request against the latest version first checks object storage for a newer one,
which costs a storage round trip on every read; a request for a pinned version skips it.

Two REST behaviours shape the code: a take returns rows sorted by row ID rather than in request
order, so results are matched back by `_rowid`; and a query or take on a Blob V2 column returns the
blob descriptors (location and size), not the bytes. Blob tables are therefore read with
`fetch_blob_ranges`: each batch of Zarr reads becomes a few requests of up to `blob_batch_bytes`
each, in flight together, each carrying many (row ID, offset, length) ranges. The batched endpoint
needs Enterprise v1.13+ and lancedb 0.42+; against an older server the SDK falls back to one request
per range. From v1.13 the plan executor serves blob ranges and caches bytes stored in Lance, while
external references (lance_zarr.references) are never cached.

Results are read with `to_batches()`, which an Enterprise server from v1.14 streams to lancedb 0.42+
batch by batch instead of as one buffered response.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import lancedb
import pyarrow as pa
from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import Buffer, BufferPrototype

from lance_zarr.batching import TickBatcher
from lance_zarr.store import SHARD_INDEX_COLUMNS, ShardIndex, _blob_range, _slice, shard_index_answer
from lance_zarr.tensor_store import LanceTensorStore

DEFAULT_REGION = "us-east-1"


def connect_table(table: str, *, database: str, host: str, api_key: str, region: str = DEFAULT_REGION,
                  version: int | str | None = None):
    """Open a remote table pinned to `version` (a number or tag), or to the latest version now."""
    db = lancedb.connect(f"db://{database}", host_override=host, api_key=api_key, region=region)
    tbl = db.open_table(table)
    tbl.checkout(tbl.version if version is None else version)
    return tbl


def _collect(query) -> pa.Table:
    """A query's result read batch by batch (streamed by v1.14+ servers), then joined."""
    batches = list(query.to_batches())
    return pa.Table.from_batches(batches) if batches else pa.table({})


def scan_with_row_ids(tbl, columns: list[str]) -> pa.Table:
    """Every row of `columns` plus `_rowid`. A remote query needs an explicit limit to return all rows."""
    return _collect(tbl.search().select(columns).with_row_id(True).limit(tbl.count_rows()))


def take_in_order(tbl, row_ids: list[int], column: str) -> pa.Array:
    """`column` for `row_ids`, in the order given (the REST take answers in row-ID order)."""
    got = _collect(tbl.take_row_ids(row_ids).select([column]).with_row_id())
    position = {rid: i for i, rid in enumerate(got.column("_rowid").to_pylist())}
    return got.column(column).take(pa.array([position[r] for r in row_ids])).combine_chunks()


class _Row(NamedTuple):
    """What a read needs to know about one key: its row, its blob's size and its stored shard index."""

    row_id: int
    size: int | None  # blob tables: the value's size, None when the value is null; binary tables: None
    shard_index: ShardIndex | None


# A Blob V2 external reference whose descriptor records size 0 has an unspecified size (the whole object).
_EXTERNAL_BLOB_KIND = 3


_DELETED = object()
_SCHEMA = pa.schema([pa.field("key", pa.string(), nullable=False), pa.field("value", pa.large_binary())])
# MemWAL needs an unenforced primary key. The SDK will not set one on a remote table, so a WAL
# table declares it in the field metadata Lance reads when the table is created.
_LSM_SCHEMA = pa.schema([
    pa.field("key", pa.string(), nullable=False,
             metadata={"lance-schema:unenforced-primary-key": "true",
                       "lance-schema:unenforced-primary-key:position": "0"}),
    pa.field("value", pa.large_binary()),
])
# A WAL-backed table cannot report a base-plus-memtable row count, so key scans use a fixed cap.
_LSM_SCAN_LIMIT = 100_000_000
# The WAL shard rejects a request body over 16 MiB (sophon_core::wal::DEFAULT_MAX_BODY_BYTES),
# and the query node reports that as the shard being unreachable, so LSM merges are split.
_LSM_MAX_REQUEST_BYTES = 8 * 1024 * 1024


def _sql_in(keys: Iterable[str]) -> str:
    return ", ".join("'" + k.replace("'", "''") + "'" for k in keys)


class LanceDBStore(Store):
    """A Zarr store over a `key`/`value` table (the `LanceStore` layout) served by LanceDB Enterprise.

    Read-only stores pin a version and read by row ID. With `key_lookup="map"` every key's row (and,
    for a Blob V2 table, its size and stored shard index) comes from one scan at open, so opening
    costs grow with the number of keys. With `key_lookup="index"` the store opens without reading
    anything: each batch of reads looks up its keys not seen before with one `key IN (...)` query,
    answered by the table's BTREE on `key`, and keeps up to `key_cache_size` of them (a pinned
    version never changes, so cached rows and misses stay valid). For a binary table that query
    returns the values too, so a first read is one request. Writable stores buffer
    `set`/`delete` and `commit()` them as one REST `merge_insert` on `key` plus one delete. With
    `use_lsm=True` the merge goes through Enterprise's MemWAL: the table gets an unenforced primary
    key on `key` and an LSM write spec, writes land in the WAL shard instead of creating a Lance
    version each, and reads become key-filter queries, because a take by row ID cannot see rows
    still in the memtables.
    """

    supports_writes = True
    supports_deletes = True
    supports_listing = True
    supports_partial_writes = False

    def __init__(self, table: str, *, database: str, host: str, api_key: str, read_only: bool = True,
                 version: int | str | None = None, use_lsm: bool = False, flush_bytes: int = 256 * 1024 * 1024,
                 region: str = DEFAULT_REGION, blob_read_threads: int = 16, key_lookup: str = "map",
                 key_cache_size: int = 65_536, blob_batch_bytes: int = 16 * 1024 * 1024) -> None:
        super().__init__(read_only=read_only or version is not None)
        self.table_name, self.database, self.host, self.api_key, self.region = table, database, host, api_key, region
        self.use_lsm, self.flush_bytes, self.requested_version = use_lsm, flush_bytes, version
        if key_lookup not in ("map", "index"):
            raise ValueError(f"key_lookup must be 'map' or 'index', got {key_lookup!r}")
        self.key_lookup, self.key_cache_size, self.blob_batch_bytes = key_lookup, key_cache_size, blob_batch_bytes
        db = lancedb.connect(f"db://{database}", host_override=host, api_key=api_key, region=region)
        # Listing tables makes the query node list the database in object storage, so a
        # read-only store opens the table directly.
        if not self.read_only and table not in db.list_tables().tables:
            db.create_table(table, schema=_LSM_SCHEMA if use_lsm else _SCHEMA)
        try:
            self._tbl = db.open_table(table)
        except ValueError as e:
            raise FileNotFoundError(f"table {database}/{table} does not exist") from e
        self._blob = "value" in self._tbl.blob_columns()
        # A reference table built with offsets="per_shard" (lance_zarr.references) carries each shard's index.
        self._has_shard_index = all(c in self._tbl.schema.names for c in SHARD_INDEX_COLUMNS)
        if self._blob and (use_lsm or not self.read_only):
            raise NotImplementedError("Blob V2 value columns are read-only through this store")
        # Rows of the pinned version by key; None marks a key the table does not hold. The whole table
        # with key_lookup="map", the keys read most recently (up to key_cache_size) with "index".
        self._rows: OrderedDict[str, _Row | None] = OrderedDict()
        self._rows_lock = threading.Lock()  # lookups fill the cache from worker threads
        self.shard_index_hits = 0
        self.key_lookups = 0  # `key IN (...)` queries (key_lookup="index")
        self.range_requests = 0  # fetch_blob_ranges calls
        self.blob_read_threads = blob_read_threads
        self._blob_pool = ThreadPoolExecutor(max_workers=blob_read_threads)
        if use_lsm and self._tbl.get_lsm_write_spec() is None:
            self._tbl.set_lsm_write_spec(lancedb.LsmWriteSpec.unsharded().with_maintained_indexes([]))
        self._buffer: dict[str, bytes | object] = {}
        self._buffer_bytes = 0
        self.rest_reads = 0
        self.commits = 0
        self._load()
        self._batcher: TickBatcher[tuple[str, ByteRequest | None], bytes | None] = TickBatcher(self._fetch)

    def _load(self) -> None:
        """Pin the version and reset the rows. LSM tables read the latest state (memtables have no version)."""
        self._rows.clear()
        if self.use_lsm:
            keys = _collect(self._tbl.search().select(["key"]).limit(_LSM_SCAN_LIMIT))
            self._keys = dict.fromkeys(keys.column("key").to_pylist()) if keys.num_rows else {}
            self.version = None
            return
        if self.requested_version is None:
            self._tbl.checkout_latest()
        self._tbl.checkout(self._tbl.version if self.requested_version is None else self.requested_version)
        self.version = self._tbl.version
        if self.key_lookup == "map":
            self._rows.update(self._rows_of(scan_with_row_ids(self._tbl, self._row_columns())))

    def _row_columns(self) -> list[str]:
        """Columns a key's row is resolved from: the blob descriptor carries the value's size."""
        return ["key"] + (["value"] if self._blob else []) + (SHARD_INDEX_COLUMNS if self._has_shard_index else [])

    def _rows_of(self, table: pa.Table) -> dict[str, _Row]:
        if not table.num_rows:
            return {}
        keys, row_ids = table.column("key").to_pylist(), table.column("_rowid").to_pylist()
        n = len(keys)
        if self._blob:
            descriptors = table.column("value").to_pylist()
            sizes = [None if d is None else d["size"] for d in descriptors]
            unsized = [i for i, d in enumerate(descriptors)
                       if d is not None and d["kind"] == _EXTERNAL_BLOB_KIND and d["size"] == 0]
            if unsized:  # the SDK sizes these handles from the referenced object
                files = self._tbl.fetch_blob_files("value", [row_ids[i] for i in unsized])
                for i, f in zip(unsized, files):
                    sizes[i] = None if f is None else f.size()
        else:
            sizes = [None] * n
        if self._has_shard_index:
            indexes, locations = (table.column(c).to_pylist() for c in SHARD_INDEX_COLUMNS)
            shard = [None if i is None else (i, loc) for i, loc in zip(indexes, locations)]
        else:
            shard = [None] * n
        return {k: _Row(r, s, e) for k, r, s, e in zip(keys, row_ids, sizes, shard)}

    # ---- reads ---------------------------------------------------------------------

    def _known_row(self, key: str) -> tuple[bool, _Row | None]:
        """(known, row) without a request: every key is known with "map", cached keys with "index"."""
        if self.key_lookup == "map":
            return True, self._rows.get(key)
        with self._rows_lock:
            if key in self._rows:
                self._rows.move_to_end(key)
                return True, self._rows[key]
        return False, None

    def _resolve(self, keys: list[str], values: dict[int, bytes | None] | None = None) -> dict[str, _Row | None]:
        """The rows of `keys`, looking up the ones not known yet with one BTREE-filtered query.

        With `values` (binary tables only), that query also reads the looked-up values into it, by row ID.
        """
        out, missing = {}, []
        for k in keys:
            known, row = self._known_row(k)
            if known:
                out[k] = row
            else:
                missing.append(k)
        if missing:
            self.key_lookups += 1
            columns = self._row_columns() + (["value"] if values is not None else [])
            table = _collect(self._tbl.search().where(f"key IN ({_sql_in(missing)})").select(columns)
                             .with_row_id(True).limit(len(missing)))
            found = self._rows_of(table)
            if values is not None and table.num_rows:
                values.update(zip(table.column("_rowid").to_pylist(), table.column("value").to_pylist()))
            with self._rows_lock:
                for k in missing:
                    out[k] = found.get(k)
                    self._rows[k] = out[k]
                while len(self._rows) > self.key_cache_size:
                    self._rows.popitem(last=False)
        return out

    def _fetch(self, requests: list[tuple[str, ByteRequest | None]]) -> list[bytes | None]:
        self.rest_reads += 1
        keys = list(dict.fromkeys(k for k, _ in requests))
        if self.use_lsm:
            got = _collect(self._tbl.search().where(f"key IN ({_sql_in(keys)})").select(["key", "value"])
                           .limit(len(keys)))
            values = dict(zip(got.column("key").to_pylist(), got.column("value").to_pylist())) if got.num_rows else {}
            return [None if values.get(k) is None else _slice(values[k], r) for k, r in requests]
        values_by_id: dict[int, bytes | None] = {}
        rows = self._resolve(keys, None if self._blob else values_by_id)
        out: list[bytes | None] = [None] * len(requests)
        pending = []
        for i, (k, r) in enumerate(requests):
            row = rows.get(k)
            if row is None:
                continue
            index = shard_index_answer(row.shard_index, r)
            if index is not None:
                self.shard_index_hits += 1
                out[i] = index
            else:
                pending.append((i, row, r))
        if self._blob:
            self._read_blob_ranges(pending, out)
        else:
            ids = list(dict.fromkeys(row.row_id for _, row, _ in pending if row.row_id not in values_by_id))
            if ids:
                values_by_id.update(zip(ids, take_in_order(self._tbl, ids, "value").to_pylist()))
            for i, row, r in pending:
                v = values_by_id[row.row_id]
                out[i] = None if v is None else _slice(v, r)
        return out

    def _read_blob_ranges(self, pending: list[tuple[int, _Row, ByteRequest | None]], out: list) -> None:
        """Read the ranges with `fetch_blob_ranges` calls of up to `blob_batch_bytes` each, all in flight at once."""
        groups: list[list[tuple[int, tuple[int, int, int]]]] = [[]]
        group_bytes = 0
        for i, row, r in pending:
            if row.size is None:  # a null value
                continue
            start, length = _blob_range(r, row.size)
            if length <= 0:
                out[i] = b""
                continue
            if groups[-1] and group_bytes + length > self.blob_batch_bytes:
                groups.append([])
                group_bytes = 0
            groups[-1].append((i, (row.row_id, start, length)))
            group_bytes += length
        groups = [g for g in groups if g]
        self.range_requests += len(groups)

        def read(group):
            return group, self._tbl.fetch_blob_ranges("value", [request for _, request in group]).to_pylist()

        for group, values in self._blob_pool.map(read, groups):
            for (i, _), v in zip(group, values):
                out[i] = v

    async def get(self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None) -> Buffer | None:
        if byte_range is not None and not isinstance(
            byte_range, (RangeByteRequest, OffsetByteRequest, SuffixByteRequest)
        ):
            raise TypeError(f"Unexpected byte_range, got {byte_range!r}")
        if key in self._buffer:
            v = self._buffer[key]
            return None if v is _DELETED else prototype.buffer.from_bytes(_slice(v, byte_range))
        if self.use_lsm:
            if key not in self._keys:
                return None
        else:
            known, row = self._known_row(key)
            if known and row is None:
                return None
            index = shard_index_answer(row.shard_index, byte_range) if row is not None else None
            if index is not None:  # zarr's shard-index read, answered from the stored index without a request
                self.shard_index_hits += 1
                return prototype.buffer.from_bytes(index)
        data = await self._batcher.submit((key, byte_range))
        return None if data is None else prototype.buffer.from_bytes(data)

    async def get_partial_values(self, prototype: BufferPrototype,
                                 key_ranges: Iterable[tuple[str, ByteRequest | None]]) -> list[Buffer | None]:
        return list(await asyncio.gather(*(self.get(k, prototype, r) for k, r in key_ranges)))

    async def exists(self, key: str) -> bool:
        if key in self._buffer:
            return self._buffer[key] is not _DELETED
        if self.use_lsm:
            return key in self._keys
        known, row = self._known_row(key)
        if not known:
            row = (await asyncio.to_thread(self._resolve, [key]))[key]
        return row is not None

    # ---- writes --------------------------------------------------------------------

    def _check_writable_sync(self) -> None:
        if self.read_only:
            raise ValueError("store is read-only")

    async def set(self, key: str, value: Buffer) -> None:
        self._check_writable_sync()
        data = value.to_bytes()
        self._buffer[key] = data
        self._buffer_bytes += len(data)
        if self._buffer_bytes >= self.flush_bytes:
            await asyncio.get_running_loop().run_in_executor(None, self.commit)

    async def delete(self, key: str) -> None:
        self._check_writable_sync()
        self._buffer[key] = _DELETED

    def commit(self) -> None:
        """Write buffered sets as one REST merge_insert on `key`, then buffered deletes as one delete."""
        self._check_writable_sync()
        buffer, self._buffer, self._buffer_bytes = self._buffer, {}, 0
        upserts = {k: v for k, v in buffer.items() if v is not _DELETED}
        deletes = [k for k, v in buffer.items() if v is _DELETED]
        if not self.use_lsm and (upserts or deletes):
            self._tbl.checkout_latest()  # a version-pinned table reference rejects writes
        for part in self._request_parts(upserts):
            batch = pa.table({"key": list(part), "value": list(part.values())},
                             schema=_LSM_SCHEMA if self.use_lsm else _SCHEMA)
            merge = self._tbl.merge_insert("key").when_matched_update_all().when_not_matched_insert_all()
            if self.use_lsm:
                merge = merge.use_lsm(True)
            merge.execute(batch)
        if deletes:
            self._tbl.delete(f"key IN ({_sql_in(deletes)})")
        if upserts or deletes:
            self.commits += 1
            self._load()

    def _request_parts(self, upserts: dict[str, bytes]) -> list[dict[str, bytes]]:
        """One part per merge_insert request: all of it, or slices under the WAL body cap."""
        if not upserts or not self.use_lsm:
            return [upserts] if upserts else []
        parts, part, size = [], {}, 0
        for k, v in upserts.items():
            if part and size + len(v) > _LSM_MAX_REQUEST_BYTES:
                parts.append(part)
                part, size = {}, 0
            part[k] = v
            size += len(v)
        parts.append(part)
        return parts

    def close(self) -> None:
        if not self.read_only and self._buffer:
            self.commit()
        super().close()

    # ---- listing -------------------------------------------------------------------

    def _all_keys(self) -> list[str]:
        if self.use_lsm:
            keys = dict(self._keys)
        elif self.key_lookup == "index":
            keys = {k: None for b in self._tbl.search().select(["key"]).limit(self._tbl.count_rows()).to_batches()
                    for k in b.column("key").to_pylist()}
        else:
            keys = {k: None for k, row in self._rows.items() if row is not None}
        for k, v in self._buffer.items():
            if v is _DELETED:
                keys.pop(k, None)
            else:
                keys[k] = None
        return list(keys)

    async def list(self) -> AsyncIterator[str]:
        for k in self._all_keys():
            yield k

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        for k in self._all_keys():
            if k.startswith(prefix):
                yield k

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        base = prefix.rstrip("/") + "/" if prefix.rstrip("/") else ""
        seen: set[str] = set()
        for k in self._all_keys():
            if k.startswith(base):
                child = k[len(base):].split("/", 1)[0]
                if child not in seen:
                    seen.add(child)
                    yield child

    def with_read_only(self, read_only: bool = False) -> LanceDBStore:
        return LanceDBStore(self.table_name, database=self.database, host=self.host, api_key=self.api_key,
                            read_only=read_only, version=self.requested_version, use_lsm=self.use_lsm,
                            flush_bytes=self.flush_bytes, region=self.region,
                            blob_read_threads=self.blob_read_threads, key_lookup=self.key_lookup,
                            key_cache_size=self.key_cache_size, blob_batch_bytes=self.blob_batch_bytes)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LanceDBStore) and (other.host, other.database, other.table_name, other.version) == (
            self.host, self.database, self.table_name, self.version)

    def __repr__(self) -> str:
        at = "lsm" if self.use_lsm else self.version
        return f"LanceDBStore({self.host}/{self.database}/{self.table_name}@{at})"


class LanceDBTensorStore(LanceTensorStore):
    """`LanceTensorStore` over a chip table, read through the REST API."""

    def __init__(self, table: str, *, database: str, host: str, api_key: str, version: int | str | None = None,
                 array: str = "reflectance", pixels_column: str = "pixels", attributes: dict | None = None,
                 region: str = DEFAULT_REGION) -> None:
        Store.__init__(self, read_only=True)
        self._tbl = connect_table(table, database=database, host=host, api_key=api_key, region=region,
                                  version=version)
        self.uri, self.version, self.storage_options = f"{host}/{database}/{table}", self._tbl.version, None
        keys = scan_with_row_ids(self._tbl, ["t", "ty", "tx"])
        self._setup(
            keys, keys.column("_rowid").to_pylist(), self._tbl.schema.field(pixels_column).type,
            array=array, pixels_column=pixels_column,
            attributes={**(attributes or {}), "lancedb_table": self.uri, "lancedb_version": self._tbl.version},
        )

    def _take(self, rows: list) -> pa.Array:
        return take_in_order(self._tbl, rows, self.pixels_column)
