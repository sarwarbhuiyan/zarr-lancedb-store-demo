"""Lance tables that serve an existing Zarr v3 store's objects in place, as Blob V2 external references.

Nothing is copied but metadata: each chunk or shard object stays where the Zarr writer put it, and a
row holds `(uri, position, size)` for it. Metadata documents (`zarr.json`) are small and rewritten in
place when an array grows, so their bytes are stored inline, which keeps old Lance versions readable.
`LanceStore` (and `LanceDBStore` through Enterprise) read every layout below unchanged, so zarr and
xarray open the table like the original store.

`offsets` picks how much of each shard's internal layout is copied into the table:

- `"none"` (default): one row per object, referencing the whole object. For a sharded array zarr
  reads each shard's index from the object first, then the chunks it needs, exactly as it would
  from the original store, and checks the index checksum on every read.
- `"per_chunk"`: one row per inner chunk, referencing that chunk's byte range inside its shard.
  Sharded array metadata, consolidated copies included, is rewritten as unsharded (the inner chunk
  shape and inner codecs), so a chunk read is one ranged read and no shard index is ever read.
- `"per_shard"`: one row per object as in `"none"`, plus each shard's index in the table: the
  encoded index (`shard_index`, the bytes zarr asks for) and its decoded `chunk_offsets` and
  `chunk_lengths`. The store answers zarr's index read from the table, then reads chunk ranges.

CAVEAT for `"per_chunk"` and `"per_shard"`: chunk offsets are read once, when the table is built or
updated. They stay correct only while referenced objects are never modified in place. Appending new
objects (a new date writes new shard files) is safe; rewriting an existing shard is not, because the
stored offsets then point at the wrong bytes and no checksum covers a chunk read. `update_references`
refuses to continue when a referenced object's size has changed, which catches most in-place
rewrites but not one that keeps the size. Use these modes only for append-only Zarr stores.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
from collections.abc import Iterator, Mapping
from typing import Literal

import lance
import numpy as np
import pyarrow as pa
from lance.blob import Blob, blob_array
from zarr.abc.store import RangeByteRequest, Store, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

Offsets = Literal["none", "per_chunk", "per_shard"]
OFFSET_MODES: tuple[Offsets, ...] = ("none", "per_chunk", "per_shard")
CAVEAT = ("chunk offsets were read when the table was built: valid only while the referenced Zarr objects "
          "are never modified in place (append-only sources)")
META_OFFSETS, META_SOURCE, META_CAVEAT = "lance_zarr.offsets", "lance_zarr.source", "lance_zarr.caveat"
MISSING = 2**64 - 1  # zarr's shard index marks an absent inner chunk with (MISSING, MISSING)
_METADATA_SUFFIXES = ("zarr.json", ".zarray", ".zattrs", ".zgroup", ".zmetadata")
_BASE_NAME = "zarr"


class SourceChangedError(RuntimeError):
    """A referenced object changed size since it was indexed: the source is not append-only."""


def table_schema(offsets: Offsets) -> pa.Schema:
    fields = [
        pa.field("key", pa.string(), nullable=False),
        lance.blob_field("value"),
        # The source object a row reads from (the shard, for a per_chunk row) and its size when
        # indexed; null for metadata stored inline. update_references compares sizes.
        pa.field("object_key", pa.string()),
        pa.field("object_size", pa.uint64()),
    ]
    if offsets == "per_shard":
        fields += [
            pa.field("shard_index", pa.large_binary()),
            pa.field("shard_index_location", pa.string()),
            pa.field("chunk_offsets", pa.list_(pa.uint64())),
            pa.field("chunk_lengths", pa.list_(pa.uint64())),
        ]
    return pa.schema(fields, metadata={META_OFFSETS: offsets, META_CAVEAT: CAVEAT if offsets != "none" else ""})


def _is_metadata(key: str) -> bool:
    return key.rsplit("/", 1)[-1] in _METADATA_SUFFIXES


def _sharding_codec(path: str, meta: dict) -> dict | None:
    """The configuration of an array's sharding codec; None for unsharded arrays and groups.

    Raises ValueError when other codecs surround it: chunk offsets then do not describe the stored object.
    """
    codecs = meta.get("codecs", [])
    cfg = next((c["configuration"] for c in codecs if c["name"] == "sharding_indexed"), None)
    if cfg is not None and len(codecs) > 1:
        raise ValueError(f"array {path or '/'!r} has codecs outside its sharding codec "
                         f"({[c['name'] for c in codecs]}): only offsets=\"none\" can reference it")
    return cfg


def _documents(path: str, meta: dict) -> Iterator[tuple[str, dict]]:
    """(node path, metadata) of a `zarr.json` document and of every node consolidated in it."""
    yield path, meta
    for name, entry in ((meta.get("consolidated_metadata") or {}).get("metadata") or {}).items():
        yield from _documents(f"{path}/{name}" if path else name, entry)


class _Sharding:
    """The parts of one sharded array's metadata needed to find and decode its shard indexes."""

    def __init__(self, path: str, meta: dict, cfg: dict) -> None:
        self.shard_shape = meta["chunk_grid"]["configuration"]["chunk_shape"]
        self.chunk_shape = cfg["chunk_shape"]
        self.per_shard = [s // c for s, c in zip(self.shard_shape, self.chunk_shape)]
        self.n_chunks = math.prod(self.per_shard)
        names = [c["name"] for c in cfg.get("index_codecs", [])]
        if names not in (["bytes"], ["bytes", "crc32c"]) or any(
            c.get("configuration", {}).get("endian", "little") != "little" for c in cfg["index_codecs"]
        ):
            raise NotImplementedError(f"{path}: shard index codecs {names} (supported: bytes[little][+crc32c])")
        self.index_size = 16 * self.n_chunks + (4 if "crc32c" in names else 0)
        self.location = cfg.get("index_location", "end")
        encoding = meta.get("chunk_key_encoding", {"name": "default"})
        if encoding["name"] != "default":
            raise NotImplementedError(f"{path}: chunk key encoding {encoding['name']!r}")
        self.sep = encoding.get("configuration", {}).get("separator", "/")
        self.prefix = (f"{path}/" if path else "") + "c" + self.sep

    def index_request(self):
        return RangeByteRequest(0, self.index_size) if self.location == "start" else SuffixByteRequest(self.index_size)

    def owns(self, key: str) -> bool:
        return key.startswith(self.prefix)

    def decode(self, index: bytes) -> tuple[list[int], list[int]]:
        pairs = struct.unpack(f"<{2 * self.n_chunks}Q", index[: 16 * self.n_chunks])
        return list(pairs[0::2]), list(pairs[1::2])

    def chunk_key(self, shard_key: str, local: int) -> str:
        shard = [int(c) for c in shard_key[len(self.prefix):].split(self.sep)]
        inner = np.unravel_index(local, self.per_shard)
        return self.prefix + self.sep.join(str(s * n + int(i)) for s, n, i in zip(shard, self.per_shard, inner))


async def _list_sizes(source: Store) -> dict[str, int]:
    keys = [k async for k in source.list()]
    sizes = await asyncio.gather(*(source.getsize(k) for k in keys))
    return dict(zip(keys, sizes))


async def _read_all(source: Store, requests: list[tuple[str, object]]) -> list[bytes | None]:
    proto = default_buffer_prototype()
    bufs = await asyncio.gather(*(source.get(k, proto, byte_range=r) for k, r in requests))
    return [None if b is None else b.to_bytes() for b in bufs]


def _rows(source: Store, root_uri: str, objects: Mapping[str, int], offsets: Offsets) -> list[dict]:
    """Table rows for `objects` (key -> size): inline metadata plus references to everything else."""
    meta_keys = [k for k in objects if _is_metadata(k)]
    meta_bytes = dict(zip(meta_keys, sync(_read_all(source, [(k, None) for k in meta_keys]))))
    sharded: list[_Sharding] = []
    for key, data in meta_bytes.items():
        if offsets != "none" and key.endswith("zarr.json"):
            path, meta = key[: -len("zarr.json")].rstrip("/"), json.loads(data)
            cfg = _sharding_codec(path, meta)
            if cfg is not None:
                sharded.append(_Sharding(path, meta, cfg))
            for node, doc in _documents(path, meta):
                cfg = _sharding_codec(node, doc)
                if cfg is not None and offsets == "per_chunk":
                    doc["chunk_grid"]["configuration"]["chunk_shape"] = cfg["chunk_shape"]
                    doc["codecs"] = cfg["codecs"]
            if offsets == "per_chunk":
                meta_bytes[key] = json.dumps(meta, indent=2).encode()
    shard_of = {k: s for k in objects if not _is_metadata(k) for s in sharded if s.owns(k)}
    indexes: dict[str, bytes] = {}
    if shard_of:
        keys = list(shard_of)
        found = sync(_read_all(source, [(k, shard_of[k].index_request()) for k in keys]))
        indexes = {k: v for k, v in zip(keys, found) if v is not None}

    root = root_uri.rstrip("/")
    rows: list[dict] = []
    for key, data in meta_bytes.items():
        rows.append({"key": key, "value": Blob.from_bytes(data), "object_key": None, "object_size": None})
    for key, size in objects.items():
        if _is_metadata(key):
            continue
        shard = shard_of.get(key)
        if offsets == "per_chunk" and shard is not None:
            for local, (off, n) in enumerate(zip(*shard.decode(indexes[key]))):
                if (off, n) != (MISSING, MISSING):
                    rows.append({"key": shard.chunk_key(key, local), "value": Blob.from_uri(f"{root}/{key}", off, n),
                                 "object_key": key, "object_size": size})
            continue
        row = {"key": key, "value": Blob.from_uri(f"{root}/{key}", 0, size), "object_key": key, "object_size": size}
        if offsets == "per_shard":
            index = indexes.get(key)
            chunk_offsets, chunk_lengths = shard.decode(index) if index is not None else (None, None)
            row |= {"shard_index": index, "shard_index_location": shard.location if shard else None,
                    "chunk_offsets": chunk_offsets, "chunk_lengths": chunk_lengths}
        rows.append(row)
    return rows


def _to_table(rows: list[dict], schema: pa.Schema) -> pa.Table:
    cols = {f.name: [r.get(f.name) for r in rows] for f in schema}
    arrays = [blob_array(cols[f.name]) if f.name == "value" else pa.array(cols[f.name], f.type) for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


def reference_zarr(source: Store, root_uri: str, table_uri: str, *, offsets: Offsets = "none",
                   objects: Mapping[str, int] | None = None,
                   storage_options: dict[str, str] | None = None) -> lance.LanceDataset:
    """Create a Lance table at `table_uri` that serves the Zarr store `source` in place.

    `source` reads the Zarr objects (metadata, and shard indexes for the offset modes); `root_uri` is
    the same store's root as Lance should reference it (`s3://bucket/prefix`, `file:///path`).
    `objects` (key -> size) skips listing the source when the caller already has a listing.
    `offsets="per_chunk"` or `"per_shard"` requires an append-only source; see the module caveat. Both
    raise ValueError for an array with codecs before or after its sharding codec.
    """
    if offsets not in OFFSET_MODES:
        raise ValueError(f"offsets must be one of {OFFSET_MODES}")
    objects = dict(objects) if objects is not None else sync(_list_sizes(source))
    schema = table_schema(offsets)
    schema = schema.with_metadata({**schema.metadata, META_SOURCE.encode(): root_uri.encode()})
    table = _to_table(_rows(source, root_uri, objects, offsets), schema)
    # The Zarr root is registered as a base: Lance only follows external references under a base.
    return lance.write_dataset(table, table_uri, schema=schema, mode="create", data_storage_version="2.2",
                               storage_options=storage_options,
                               initial_bases=[lance.DatasetBasePath(root_uri.rstrip("/"), name=_BASE_NAME)])


def update_references(source: Store, table_uri: str, *, objects: Mapping[str, int] | None = None,
                      storage_options: dict[str, str] | None = None) -> dict[str, int]:
    """Bring a reference table up to date after the source Zarr store grew, as one new Lance version.

    Metadata documents are re-copied; objects not yet referenced are added. A referenced object whose
    size changed means the source was modified in place, which invalidates stored offsets (and, for
    whole-object references, the stored size): `SourceChangedError`, and nothing is written.
    """
    ds = lance.dataset(table_uri, storage_options=storage_options)
    meta = {k.decode(): v.decode() for k, v in (ds.schema.metadata or {}).items()}
    offsets, root_uri = meta[META_OFFSETS], meta[META_SOURCE]
    objects = dict(objects) if objects is not None else sync(_list_sizes(source))
    known = ds.to_table(columns=["object_key", "object_size"], filter="object_key IS NOT NULL")
    indexed = dict(zip(known.column("object_key").to_pylist(), known.column("object_size").to_pylist()))
    changed = sorted(k for k, size in indexed.items() if k in objects and objects[k] != size)
    if changed:
        raise SourceChangedError(f"{len(changed)} referenced objects changed size (first: {changed[0]}); "
                                 f"this table requires an append-only source: {CAVEAT}")
    # Every metadata document (to re-copy, and to know which arrays are sharded) plus new objects only,
    # so an update reads the shard index of new shards alone.
    todo = {k: s for k, s in objects.items() if _is_metadata(k) or k not in indexed}
    rows = _rows(source, root_uri, todo, offsets)
    if rows:
        ds.merge_insert("key").when_matched_update_all().when_not_matched_insert_all().execute(
            _to_table(rows, ds.schema))
    return {"rows_written": len(rows), "new_objects": sum(not _is_metadata(k) for k in todo)}
