# Zarr store backed by Lance

This repo tests how far a Zarr store backed by Lance gets with features that exist today. It
started from a design drafted in a conversation about a Zarr store to lancedb.

Except where a section says otherwise, the numbers below come from one Mac (Apple silicon), and the
object-store numbers from MinIO in Docker with injected latency, not from S3. The exceptions are in
[Real S3 in region, through v1.14.0](#real-s3-in-region-through-v1140): the sharded and referenced
layouts and the demo app's region ran on an EC2 instance against S3 in the same region, and the demo
app's region is real data. The caveats section says what each setup does and does not show.

The MinIO-rig and older Enterprise numbers were measured with pylance 13.0.0 and LanceDB 0.40.0
(zarr-python 3.4.1, Icechunk 2.3.0). The project now locks pylance 14.0.3 and LanceDB 0.42.0b20, and
those numbers have not been re-measured with them.

## Findings

- **A Zarr store over a Lance table works.** `LanceStore` keeps one Lance row per Zarr key. It
  passes zarr-python's own store test suite with a plain binary value column and with a Blob V2
  value column. xarray writes and reads datasets through it unchanged.
- **Lance versions and tags behave as Zarr snapshots.** Each `commit()` is one Lance version.
  A store opened at a version number or tag is a read-only view of that state.
- **Zarr sharding works inside Lance.** With a Blob V2 value column, the shard-index and chunk
  reads become blob byte-range reads. The Lance layout sends exactly the same requests and
  bytes to object storage as sharded Zarr on plain objects.
- **A Zarr view over decoded tensors works.** `LanceTensorStore` serves a Zarr array from a
  table with one decoded image chip per row, and the same rows answer SQL filters and vector
  search. It was the fastest layout for the AOI workload on local disk. On the object-store rig it sent far fewer
  requests than any other small-chunk layout but was slower than Icechunk, up to twice as slow
  on a full date, because Lance stores the chips uncompressed and it reads about 1.7 times the
  bytes.
- **On object storage, the chunk layout decides read cost, not the container.** On the rig,
  Lance with small chunks was level with Icechunk at Zarr's default concurrency and up to about
  a third slower at higher concurrency. On local disk it was faster. Lance with big chunks
  matched Zarr with big chunks. Lance does not make a poor chunk layout cheaper.
- **Lance sends fewer requests for the same chunks.** A Lance `take` merges adjacent rows into
  one request, so small-chunk Lance sent up to 68% fewer requests than Icechunk. On this rig
  that did not make it faster. On S3 it would lower request cost; whether it lowers latency
  needs a real S3 run.
- **Grid-cell filters plus vector search work in LanceDB.** H3 and S2 cell IDs stored as uint64
  with BTREE indexes turn "inside this parent cell" and "inside this S2 covering" into range
  filters. Both returned exactly the rows found by checking every cell in Python, including S2
  IDs above the signed 64-bit range, and the query plan shows the BTREE lookup feeding the vector
  search as its prefilter.
- **Through LanceDB Enterprise, a warm cache made small-chunk and tensor reads two to nine times
  faster than direct reads.** The small chunks sit in a `large_binary` column. The gain needs the
  reader to pin a table version; unpinned, each read pays an object-store round trip for a
  version check. Cold reads are slower than direct because the plan executor's disk cache
  fetches misses in 32 KiB requests; a larger `--disk-cache-page-size` fixes that today.
- **Writes through Enterprise work, including MemWAL.** With 4 concurrent writers, MemWAL was the
  fastest commit path and created no Lance version per commit. Its 16 MiB request cap surfaces as
  a misleading 503.
- **An existing plain Zarr store can be served through Lance without copying it.** A table of
  Zarr keys and Blob V2 external references to the store's objects is 0.07% of the Zarr bytes and
  reads correctly through `LanceStore` and through Enterprise. Read directly, it sends exactly the
  requests and bytes plain Zarr sends and runs close to it. With metadata stored inline, Lance
  versions and tags work as snapshots of the plain store when data is only appended; an in-place
  overwrite breaks old versions. Through Enterprise, referenced bytes bypass the cache: cold and
  warm reads take the same time, 1.3 to 2 times longer than direct.
- **Blob V2 reads through Enterprise are cached from v1.13 when the bytes are stored in Lance;
  external references never are.** Before v1.13 the query node served every blob byte range itself
  and nothing was cached. v1.13 (ENT-3108, ENT-3100) moved blob reads onto the plan executor and
  added a batched range endpoint. Small chunks still read faster from a `large_binary` column,
  measured with an earlier client that sent one request per range (lancedb 0.40.0): on S3 through
  v1.14, 128 warm patches took 5.66 s from Blob V2 against 0.58 s from `large_binary`.
  `LanceDBStore` now batches ranges; that has not been re-measured on these tables.
- **Chunk offsets can live in the table, for append-only sources.** `lance_zarr.references` can
  read each shard's index once and store it, so a read skips the index round trip: about half the
  time for small-window reads. Valid only while referenced Zarr objects are never rewritten in place.
  On S3 in region, a `"per_shard"` table served through v1.14 read 128 patches in 3.75 s, against
  6.44 s for the same sharded Zarr read directly.
- **The 20 ms MinIO rig matched in-region S3.** Direct reads of the sequential patches on real S3
  came within about 10% of the rig for every sharded and referenced layout.
- **For a real region, references in place of a copy save the whole second copy but give up the
  cache.** The Earth Embeddings demo app's 3,775 km² over 5 years is 23.3 GB of Zarr shards on S3. A
  `"per_shard"` reference table over them is 2.35 MB, where the app's copy in Lance is another
  23.3 GB. Uncached, the references were the fastest way to read the app's evidence windows: 28.8 s
  direct and 35.8 s through v1.14, against 41.5 s for the Zarr and 40.0 s for the Lance copy. Warm
  through v1.14 the copy took 6.5 s, 5.5 times faster. Cold it took 159 s with the plan executor's
  default 32 KiB disk-cache pages and 42 s with 1 MiB pages.
- **Finding one chunk in a 10-million-chunk array does not need the whole key list.** Icechunk
  reads an array's whole manifest before its first chunk unless the manifest is split: 18.5 MB
  at 1 million chunks here, about 18 bytes per chunk. `LanceStore(key_lookup="index")` answers
  each read from a BTREE on `key` instead: 0.26 MB for the first chunk at 1 million chunks and
  0.46 MB at 10 million, with nothing to configure. From a cold process on this rig that is not
  faster (0.33 s against 0.26 s at 1 million), because Lance opens with more round trips.
  Through LanceDB Enterprise, where the index pages stay in the shared cache, a new process read
  any chunk of the 10-million-chunk array in 10 to 50 ms with no object-store requests; Icechunk
  caches manifests per process only, so every new process fetches them again.
- **Two Lance gaps showed up, both with clear paths.** Format 2.2 compresses scalar, binary and
  string columns, but never fixed-size lists, the type a tensor or chip column uses;
  [lance-format/lance#5021](https://github.com/lance-format/lance/issues/5021) covers it.
  `Dataset.read_blob_ranges` re-reads blob descriptors on every call, which costs an extra round
  trip on short reads; no issue exists yet. Details are in the gaps section.

## What is in the repo

| Path | What it is |
|---|---|
| [lance_zarr/store.py](lance_zarr/store.py) | `LanceStore`: a full zarr-python v3 `Store` over a Lance dataset with `key` and `value` columns |
| [lance_zarr/tensor_store.py](lance_zarr/tensor_store.py) | `LanceTensorStore`: a read-only Zarr view over a table of decoded chips in a fixed-shape tensor column |
| [lance_zarr/remote.py](lance_zarr/remote.py) | `LanceDBStore` and `LanceDBTensorStore`: the same layouts read and written through LanceDB Enterprise's REST API |
| [lance_zarr/counting.py](lance_zarr/counting.py) | `CountingStore`: wraps any store and counts gets, ranged gets and bytes |
| [lance_zarr/references.py](lance_zarr/references.py) | `reference_zarr` / `update_references`: a reference table over an existing Zarr store, with the `offsets` flag for append-only sources |
| [tests/](tests/) | zarr's store conformance suite against `LanceStore`, reference tables in every offsets mode, `LanceDBStore`'s binary read path over a local table, a tensor-view test, and a versioning smoke test |
| [demo/dual_table.py](demo/dual_table.py) | The Gemini dual-table design built for real: a per-pixel LanceDB table plus Zarr chunks in Lance |
| [demo/reference_zarr.py](demo/reference_zarr.py) | An existing plain Zarr store served through `LanceStore` by reference, plus re-indexing after an append |
| [bench/](bench/) | Layout builder, read workloads, report generator, and the diagnostics quoted below |
| [bench/manifest_scale.py](bench/manifest_scale.py) | One chunk out of 10 thousand to 10 million: Icechunk manifests, split or not, against Lance key lookups |
| [scripts/](scripts/) | MinIO and toxiproxy up and down, LanceDB Enterprise over the MinIO bucket or an S3 bucket, and a latency proxy that counts requests |
| [results/](results/) | Raw JSON and text output behind the measurements in this README, except where the text says no results file is committed |

## How `LanceStore` maps Zarr onto Lance

- **Rows.** One row per Zarr key, metadata documents and chunks alike. The key is the full
  Zarr key, such as `rgb_nir/c/3/0/1/2`, so time, band and chunk position never collide.
- **Reads.** zarr-python issues one `get` per chunk, with up to `async.concurrency` in flight.
  The store collects every `get` from the same event-loop tick and resolves them with one Lance
  `take`. By default a key-to-row map is built when the store opens, the same way Icechunk
  loads its manifest. With `key_lookup="index"` nothing is read at open: each batch finds
  its rows with one `key IN (...)` filter, answered by a BTREE on `key` (`create_key_index()`), then
  fetches the values by row ID, so a read costs about the same whether the table holds ten thousand
  keys or ten million.
- **Byte ranges.** With a binary value column, the store reads the value and slices it. With a
  Blob V2 value column, every read is a blob byte range. When the store opens, it opens one
  `BlobFile` handle per row from the blob descriptors in a single read. Each handle knows its
  blob's location and size, so a read costs one request per range: `BlobFile.read_ranges` per
  blob, with blobs read in parallel.
- **Writes.** `set` and `delete` are buffered and written as one Lance version by `commit()`:
  a `merge_insert` on `key`, then one delete. `autocommit=True` commits on every call, which is
  what the conformance suite expects.
- **Snapshots.** `tag(name)` tags the current version. `LanceStore(uri, version="name")` opens it
  read-only.

The conformance suite in `tests` runs for both value encodings and both key lookups. The tests it
skips cover optional synchronous store methods that zarr-python does not require.

## `LanceTensorStore`: the Zarr API without Zarr chunks

The table has one row per (time, tile row, tile column), with the pixels in a fixed-shape tensor
column of shape (bands, 64, 64) and ordinary columns beside it, such as an embedding vector,
cloud fraction and acquisition time. The store synthesizes the Zarr metadata for an array of
shape (time, band, y, x) with one chip per chunk and the plain `bytes` codec. It serves each
chunk key from its row. Zarr and xarray assemble windows across chips. The same rows answer
`to_table(filter="cloud_frac < 0.1")` and LanceDB vector search without going through Zarr.

This is the closest thing here to "keep the Zarr API but not Zarr files". It is read-only.
Writing through the Zarr API into tensor rows is not implemented.

## Dual-table demo

[demo/dual_table.py](demo/dual_table.py) builds a 512 × 512 pixel region near Manaus, with 12
dates of 4-band imagery and a 128-d embedding per pixel. The region sits on S2 face 4, where
level-16 cell IDs exceed the signed 64-bit range.

- **Table 2** is an xarray Dataset (`rgb_nir` and an int8 `tessera` cube) written with
  `to_zarr` into a Blob V2 `LanceStore`, committed and tagged `demo-v1`.
- **Table 1** is a LanceDB table with one row per pixel: uint64 `h3` (resolution 13), `h3_r11`,
  `s2_l16`, year, global `y` and `x`, and a float32 embedding. It has an IVF_PQ index on the
  embedding and BTREE indexes on `h3`, `s2_l16` and `year`.

What it checks, from [results/dual_table.json](results/dual_table.json):

| Check | Result |
|---|---|
| Vector search, then xarray windows of 100 × 100 px × 12 dates around 5 hits, from the tagged snapshot | windows equal the source cube |
| H3 resolution-9 parent as one `BETWEEN` on the resolution-13 column | 1,094 rows; checking every cell in Python finds 1,094 |
| S2 covering of 4 cells as an OR of `BETWEEN` ranges, largest ID 10550813662019321855 | 50,234 rows; checking every cell in Python finds 50,234 |
| Both filters as vector-search prefilters | `ScalarIndexQuery` on the BTREE feeds the ANN search ([plans](results/dual_table_plans.txt)) |
| Pixels per H3 resolution-11 cell | mean 22, min 1, max 25 |
| Embeddings stored twice, as the design does | 134 MB raw float32 in Table 1, 34 MB raw int8 in Table 2 |

The H3 trick: an H3 index stores one 3-bit digit per resolution, so every descendant of a cell
at a finer resolution shares its prefix. Setting the resolution field to the child resolution
and filling the new digits with 0 gives the low end of one contiguous uint64 range. Filling
them with 6 gives the high end. S2 cells have the same property through `range_min` and
`range_max`. H3 containment is hierarchical: children cover their parent only approximately, so
"inside this parent" means H3's parent relation, not exact polygon containment. S2 coverings are
exact unions of cells.

Resolution 11 is about 21 pixels of 10 m per cell, so a row per resolution-11 cell is not a row
per pixel. Resolution 13 (about 44 m²) gives each pixel its own cell, which is what Table 1 uses.

## Benchmarks

### Data and layouts

A synthetic cube of 12 dates × 14 bands × 1024 × 1024 uint16, 352 MB raw: smooth fields plus
noise. Every layout that compresses uses Blosc with zstd level 5 and byte shuffle.

| Layout | What it stores | Size | Files |
|---|---|---|---|
| `zarr_big` | Zarr v3, 512 × 512 chunks with all 14 bands | 206 MB | 50 |
| `zarr_sharded` | Zarr v3, 64 × 64 chunks inside 512 × 512 shards | 210 MB | 50 |
| `icechunk_small` | Icechunk, 64 × 64 chunks | 210 MB | 3,079 |
| `lance_big` | `LanceStore`, binary column, 512 × 512 chunks | 206 MB | 4 |
| `lance_small` | `LanceStore`, binary column, 64 × 64 chunks | 210 MB | 4 |
| `lance_sharded_blob` | `LanceStore`, Blob V2 column, 64 × 64 chunks inside 512 × 512 shards | 210 MB | 52 |
| `lance_tensor` | `LanceTensorStore`, one 14 × 64 × 64 chip per row, uncompressed | 353 MB | 10 |

Each workload runs as a sequence of reads, the way an analysis loop issues them. The first,
counted pass checks every window against the source cube.

- **20 AOIs**: 20 windows of 100 × 100 px across all 12 dates and 14 bands.
- **128 patches**: 128 windows of 32 × 32 px, each on one date.
- **One full date**: all bands of one date.

In the tables, "gets" counts zarr-level store calls. The Lance stores batch those into fewer
Lance calls, which issue their own HTTP requests. Those are counted separately below.

### Local disk, warm page cache

| Layout | 20 AOIs | 128 patches | One full date |
|---|---|---|---|
| zarr_big | 0.31 s · 315 gets · 1340 MB | 0.72 s · 143 gets · 601 MB | 0.01 s · 7 gets · 17 MB |
| zarr_sharded | 0.32 s · 699 gets · 193 MB | 0.15 s · 290 gets · 36 MB | 0.03 s · 7 gets · 18 MB |
| icechunk_small | 0.44 s · 1359 gets · 93 MB | 0.18 s · 284 gets · 19 MB | 0.07 s · 259 gets · 18 MB |
| lance_big | 0.47 s · 315 gets · 1340 MB | 0.82 s · 143 gets · 601 MB | 0.01 s · 7 gets · 17 MB |
| lance_small | 0.26 s · 1359 gets · 93 MB | 0.12 s · 284 gets · 19 MB | 0.06 s · 259 gets · 18 MB |
| lance_sharded_blob | 0.28 s · 699 gets · 193 MB | 0.19 s · 290 gets · 36 MB | 0.03 s · 7 gets · 18 MB |
| lance_tensor | 0.13 s · 1359 gets · 156 MB | 0.12 s · 284 gets · 32 MB | 0.03 s · 259 gets · 29 MB |

Local timings moved by up to about a third between runs, so treat smaller differences as noise (no
results file for the repeat runs is committed).
The tensor view is clearly fastest on the AOIs and level with small-chunk Lance on the other two
workloads. Its chunks are raw tensors, so there is no Blosc decoding step; how much of the gap
that explains was not measured separately. Small-chunk Lance is faster than Icechunk and close
to sharded Zarr. The big-chunk layouts read 1.3 GB to return 20 small windows.

### Object-store rig: MinIO with 20 ms added latency

MinIO runs in Docker. Reads go through toxiproxy, which adds 20 ± 5 ms to every response.
Writes go direct. The rig's own limits, from [results/diag_range_latency.txt](results/diag_range_latency.txt)
and [results/diag_rig_throughput.txt](results/diag_rig_throughput.txt):

| Rig measurement | Value |
|---|---|
| 64 KB range GET from a 210 MB object, direct | 3.7 ms |
| 64 KB range GET from a 0.1 MB object, direct | 1.8 ms |
| Total GET throughput, direct or through the proxy, 8 to 32 parallel | about 200 MB/s |

Docker Desktop's port forwarding caps total bandwidth at about 200 MB/s, far below what S3
gives an in-region client. Rows that read hundreds of MB are bandwidth-bound here and would be
faster on S3. Rows that read tens of MB are dominated by round trips, which this rig models
reasonably.

Zarr's default `async.concurrency` of 10:

| Layout | 20 AOIs | 128 patches | One full date |
|---|---|---|---|
| zarr_big | 7.09 s · 315 gets · 1340 MB | 6.82 s · 143 gets · 601 MB | 0.11 s · 7 gets · 17 MB |
| zarr_sharded | 2.71 s · 699 gets · 193 MB | 6.63 s · 290 gets · 36 MB | 0.16 s · 7 gets · 18 MB |
| icechunk_small | 3.70 s · 1359 gets · 93 MB | 3.42 s · 284 gets · 19 MB | 0.68 s · 259 gets · 18 MB |
| lance_big | 7.70 s · 315 gets · 1340 MB | 6.90 s · 143 gets · 601 MB | 0.12 s · 7 gets · 17 MB |
| lance_small | 3.94 s · 1359 gets · 93 MB | 3.59 s · 284 gets · 19 MB | 0.68 s · 259 gets · 18 MB |
| lance_sharded_blob | 3.31 s · 699 gets · 193 MB | 6.76 s · 290 gets · 36 MB | 0.15 s · 7 gets · 18 MB |
| lance_tensor | 4.59 s · 1359 gets · 156 MB | 3.75 s · 284 gets · 32 MB | 0.90 s · 259 gets · 29 MB |

`async.concurrency` raised to 64:

| Layout | 20 AOIs | 128 patches | One full date |
|---|---|---|---|
| zarr_big | 7.62 s · 315 gets · 1340 MB | 6.90 s · 143 gets · 601 MB | 0.11 s · 7 gets · 17 MB |
| zarr_sharded | 1.81 s · 699 gets · 193 MB | 6.58 s · 290 gets · 36 MB | 0.14 s · 7 gets · 18 MB |
| icechunk_small | 1.10 s · 1359 gets · 93 MB | 3.58 s · 284 gets · 19 MB | 0.16 s · 259 gets · 18 MB |
| lance_big | 7.51 s · 315 gets · 1340 MB | 6.95 s · 143 gets · 601 MB | 0.12 s · 7 gets · 17 MB |
| lance_small | 1.33 s · 1359 gets · 93 MB | 3.62 s · 284 gets · 19 MB | 0.22 s · 259 gets · 18 MB |
| lance_sharded_blob | 2.42 s · 699 gets · 193 MB | 6.69 s · 290 gets · 36 MB | 0.14 s · 7 gets · 18 MB |
| lance_tensor | 1.60 s · 1359 gets · 156 MB | 3.74 s · 284 gets · 32 MB | 0.31 s · 259 gets · 29 MB |

The `lance_sharded_blob` rows come from a rerun after the store started opening blob handles at
load ([results/run_s3_minio_c10_blob_rerun.json](results/run_s3_minio_c10_blob_rerun.json)). No
other layout uses that code.

### What the object-store numbers say

- **Big chunks are expensive in any container.** Both big-chunk layouts read 1.3 GB for 20
  small windows and took about 7 s, bound by this rig's bandwidth.
- **The patch workload counts round trips.** Icechunk, small-chunk Lance and the tensor view
  take one round trip per patch, about 3.5 s for 128 patches. Both sharded layouts take two,
  shard index then chunks, about 6.6 s.
- **Concurrency limits what a store can batch.** At Zarr's default of 10, a store never sees
  more than 10 chunk requests at once, so Lance has little to merge. At 64, small-chunk Lance
  went from 3.94 s to 1.33 s on the AOIs, and Icechunk went from 3.70 s to 1.10 s.
- **The tensor view trades bytes for requests.** It sent the fewest requests of any small-chunk
  layout but read about 1.7 times the bytes. On this bandwidth-limited rig the bytes won.
- **The blob-sharded layout matches sharded Zarr on I/O.** It sends the same requests and bytes,
  shown in the next table. Its remaining AOI gap of about 0.6 s is therefore on the client side,
  in the Python store or how its reads are scheduled.

### HTTP requests per workload

Counted by a proxy in front of MinIO, with opening costs excluded
([bench/diag_workload_requests.py](bench/diag_workload_requests.py)). Each cell shows the count
at concurrency 10, then at 64.

| Layout | 20 AOIs | 128 patches | One full date |
|---|---|---|---|
| zarr_sharded | 696 / 696 | 287 / 287 | 4 / 4 |
| lance_sharded_blob | 696 / 696 | 287 / 287 | 4 / 4 |
| icechunk_small | 1357 / 1357 | 282 / 282 | 257 / 257 |
| lance_small | 1144 / 819 | 212 / 212 | 204 / 83 |
| lance_tensor | 630 / 600 | 195 / 195 | 28 / 6 |

A Lance `take` of scattered rows sends one request per row, and those run in parallel. A take of
100 rows finished in 4 to 5 latency periods ([results/diag_requests.txt](results/diag_requests.txt)).
Rows that sit next to each other share a request, which is where the lower counts come from.

## Through LanceDB Enterprise

`LanceDBStore` and `LanceDBTensorStore` ([lance_zarr/remote.py](lance_zarr/remote.py)) serve the
same tables through a LanceDB Enterprise server instead of reading object storage directly.
[scripts/enterprise.sh](scripts/enterprise.sh) runs the `lancedb` CLI release
`2026-10-06.ffb7c5b7fb` as a query node plus one plan executor, with root `s3://bench`, reading
MinIO through the same 20 ms proxy. The plan executor has a 2 GiB memory page cache in front of a
disk page cache. No Agent runs, so nothing compacts or re-indexes the benchmark tables.

Reads are REST takes by row ID. The query node routes each take to the plan executor that owns
the data, which serves it from its cache or fetches it.

### Reads: cold, disk-warm and memory-warm cache

Zarr concurrency 64, from [results/run_enterprise_c64.json](results/run_enterprise_c64.json).
"Cold" restarts the plan executor with both cache tiers empty. "Disk" restarts it with only the
memory tier empty. "Memory" repeats the reads with both warm. "Direct" is the same table read
from MinIO by the client with no Enterprise in the path.

| Table | Workload | Cold | Disk | Memory | Direct |
|---|---|---|---|---|---|
| small chunks | 20 AOIs | 3.35 s | 0.62 s | 0.51 s | 1.28 s |
| small chunks | 128 patches | 4.02 s | 0.55 s | 0.38 s | 3.44 s |
| small chunks | one full date | 0.55 s | 0.11 s | 0.09 s | 0.21 s |
| tensor | 20 AOIs | 2.70 s | 0.73 s | 0.65 s | 1.56 s |
| tensor | 128 patches | 4.20 s | 0.61 s | 0.46 s | 3.65 s |
| tensor | one full date | 1.30 s | 0.23 s | 0.13 s | 0.30 s |
| big chunks | 20 AOIs | 8.52 s | 5.65 s | 5.30 s | 7.17 s |
| big chunks | 128 patches | 14.04 s | 3.00 s | 2.82 s | 6.77 s |
| big chunks | one full date | 0.59 s | 0.10 s | 0.10 s | 0.11 s |

- **A warm cache is the gain.** The 128 sequential patch reads drop from about 3.5 s to about
  0.4 s, because each read no longer pays an object-store round trip. The AOIs and full dates
  drop by two to three times against direct reads.
- **Big chunks stay expensive.** Every byte crosses the REST API to the client. The big-chunk
  table reads 1.3 GB for 20 small windows, which takes about 5 s even from memory here.
- **Cold reads are slower than direct reads**, for the reason in the next section.

### Pin a version, or every read pays a storage round trip

Under the server's default strong consistency, a request against a table's latest version first
asks object storage whether a newer version exists. With a warm cache that check is most of a
read's latency ([bench/diag_enterprise_take.py](bench/diag_enterprise_take.py)). No results file for
this table is committed:

| Warm take | Unpinned, strong consistency | `--weak-read-consistency-interval-seconds 600` | Pinned version, strong consistency |
|---|---|---|---|
| 1 row | 25.7 ms | 2.5 ms | 2.1 ms |
| 64 rows | 41.9 ms | 15.8 ms | 17.4 ms |

The stores pin a version when they open, as a Zarr snapshot reader would anyway, so the cache table
in the previous section was measured that way.

### The disk cache splits cold reads into 32 KiB requests

On a miss, the memory tier merges a run of missing pages into one wide read from the disk tier.
The disk tier then fetches each missing page with its own object-store request
(`load_missing_pages` in `sophon-caching/src/object_store/paging.rs`, unchanged on Sophon main as
of 2026-10-19). Its default page is 32 KiB. Counted with a proxy in front of MinIO
([bench/diag_enterprise_cold.py](bench/diag_enterprise_cold.py)):

| Cold pass | Disk cache, 32 KiB pages | Disk cache, 1 MiB pages | Memory cache only | Direct Lance |
|---|---|---|---|---|
| Small chunks, 20 AOIs | 3,128 requests, 2.11 s | 171 requests, 1.50 s | 621 requests, 1.70 s | 752 requests, 1.40 s |
| Tensor, one full date | 902 requests, 1.21 s | 32 requests, 0.38 s | 8 requests, 0.40 s | 6 requests, 0.22 s |

`--disk-cache-page-size` fixes the request count today, at the cost of reading more bytes: 1 MiB
pages read 179 MB for the AOIs against 104 MB with 32 KiB pages. Merging contiguous misses in the
disk tier, as the memory tier already does, would fix it without the extra bytes.

### Writes, and MemWAL

[bench/run_enterprise_writes.py](bench/run_enterprise_writes.py) writes the whole cube with
64 × 64 chunks, committing after each of the 12 dates. With 4 writers, writer i takes dates i,
i + 4 and i + 8 in its own process. Every path writes through the latency proxy, and every run is
read back and compared with the cube. Times are from
[results/run_enterprise_writes.log](results/run_enterprise_writes.log); no results file for the Lance
version counts is committed.

| Path | 1 writer | 4 writers | Median commit, 1 writer | Lance versions after |
|---|---|---|---|---|
| Sharded Zarr on MinIO, no commit step | 4.04 s | 2.13 s | – | – |
| `LanceStore` straight to MinIO | 7.10 s | 4.60 s | 0.44 s | 13 |
| `LanceDBStore`, REST merge_insert | 9.79 s | 4.52 s | 0.63 s | 14 |
| `LanceDBStore`, REST merge_insert through MemWAL | 8.44 s | 3.84 s | 0.41 s | 2 |

All four paths verified with 4 concurrent writers, and no writer hit a commit conflict. MemWAL
writes add no Lance versions; the data sits in the WAL shard until a flush. Three details:

- **The WAL needs an unenforced primary key.** The SDK refuses `set_unenforced_primary_key` on a
  remote table, and the store declares it in the `key` field's metadata when it creates the
  table. Then `set_lsm_write_spec` installs the WAL. `ALTER TABLE <t> SET WAL` does the same from
  SQL. The CLI's server always runs a local WAL shard.
- **The WAL shard caps a request body at 16 MiB.** One date's commit is about 17.5 MB. The
  oversized request comes back as a 503, "wal shard ... unreachable", which the client retries
  three times. The store now splits MemWAL merges into requests under 8 MiB.
- **A take by row ID cannot read unflushed WAL data.** On a WAL table the store reads with
  `key IN (...)` filter queries instead, which the LSM read path answers from base plus
  memtables.

### Blob byte ranges through Enterprise were uncached and one per request

This describes release 2026-10-06 and lancedb 0.40.0. From v1.13 blob reads are cached and can be
batched, and `LanceDBStore` now batches them (see the v1.14.0 update below).

A REST take on a Blob V2 column returns the blob descriptors, not the bytes. Byte ranges do exist:
`GET /v1/table/{id}/blob/{column}/{row_id}/bytes` with an HTTP Range header, which the SDK uses for
remote `BlobFile.read_range`. Each request serves one range of one row on the query node: a
descriptor take, then a read from object storage, with no plan executor and so no page cache.
Repeated 2 KB and 64 KB range reads took 46 ms each, the same as the first, against 2.1 ms for a
warm pinned take of a binary row (no results file for these timings is committed). The SDK's remote `fetch_blob_ranges`, which would batch ranges,
raises "not supported". So sharded Zarr in a blob column reads through Enterprise one range at a
time at storage latency; the binary and tensor tables use the cached take path. Batching is filed
as ENT-3100 and caching as ENT-3108.

## Plain Zarr referenced in place

A Blob V2 value can be an external reference: a URI plus an offset and size, stored without
copying the bytes. A `LanceStore` table whose rows hold each Zarr key and a reference to the
object a plain Zarr writer already produced serves that store through the Zarr API, with the
chunk bytes left where they are. The references must point under a base path registered on the
table (`initial_bases=[lance.DatasetBasePath(zarr_root, name="zarr")]`), or the write is refused.

Chunk files are written once, so they are referenced. The `zarr.json` metadata documents are
rewritten in place on every append, so [demo/reference_zarr.py](demo/reference_zarr.py) stores
their bytes inline in the same blob column. On local disk
([results/reference_zarr.json](results/reference_zarr.json)), for a chunked and a sharded Zarr v3
store:

| Check | Chunked | Sharded |
|---|---|---|
| Reads through Lance equal the source | yes | yes |
| Lance table for 13.5 MB of Zarr | 25 KB | 15 KB |
| Rows re-indexed after appending one date (listing by size and mtime; on S3 the ETag) | 20 | 5 |
| Latest version after the append | all 7 dates, exact | all 7 dates, exact |
| Version from before the append, by number and by tag | original 6 dates, exact | original 6 dates, exact |
| That old version after overwriting one date in place | read fails: short read | read fails: checksum mismatch |

So Lance versions and tags give snapshots over plain Zarr, without Icechunk and without copying
chunks, for data that is only appended. Lance versions the references, not the referenced files:
an in-place overwrite breaks the versions that pointed at the old bytes. Data that is reprocessed
in place needs new file names per write, a copy into Lance, or Icechunk.

On the object-store rig, `build_references` in [bench/common.py](bench/common.py) lists a plain
Zarr layout's objects and writes the reference table
([results/build_s3_minio_ref.json](results/build_s3_minio_ref.json)):

| Layout | References | Lance table | Files |
|---|---|---|---|
| `lance_ref_small` | `zarr_small`: 3,074 objects, 210 MB, one per 64 × 64 chunk | 151 KB | 3 |
| `lance_ref_sharded` | `zarr_sharded`: 50 objects, 210 MB | 6 KB | 3 |

### Reads, same session as the baselines

Median seconds at Zarr concurrency 10, then 64, every window verified against the source
([results/run_s3_c10_minio_ref.json](results/run_s3_c10_minio_ref.json),
[results/run_s3_c64_minio_ref.json](results/run_s3_c64_minio_ref.json)):

| Layout | Bytes live in | 20 AOIs | 128 patches | One full date |
|---|---|---|---|---|
| `zarr_small` | plain objects | 3.59 / 1.00 | 3.38 / 3.40 | 0.64 / 0.14 |
| `icechunk_small` | Icechunk | 3.58 / 1.05 | 3.40 / 3.47 | 0.66 / 0.17 |
| `lance_small` | Lance | 3.82 / 1.30 | 3.50 / 3.57 | 0.65 / 0.20 |
| `lance_ref_small` | `zarr_small`'s objects | 3.83 / 1.28 | 3.47 / 3.42 | 0.69 / 0.22 |
| `zarr_sharded` | plain objects | 2.66 / 1.77 | 6.54 / 6.58 | 0.13 / 0.12 |
| `lance_sharded_blob` | Lance | 3.25 / 2.12 | 6.59 / 6.54 | 0.15 / 0.14 |
| `lance_ref_sharded` | `zarr_sharded`'s objects | 3.34 / 2.06 | 6.56 / 6.49 | 0.16 / 0.15 |

HTTP requests at concurrency 64, counted by the proxy
([results/diag_workload_requests_ref.txt](results/diag_workload_requests_ref.txt)):

| Layout | 20 AOIs | 128 patches | One full date |
|---|---|---|---|
| `zarr_small` | 1,356 | 281 | 256 |
| `lance_ref_small` | 1,356 | 281 | 256 |
| `lance_small` | 750 | 203 | 79 |
| `zarr_sharded` | 696 | 287 | 4 |
| `lance_ref_sharded` | 696 | 287 | 4 |

- **A referenced layout sends exactly the requests and bytes of the Zarr it references.** Each
  chunk is its own object, so Lance's merging of adjacent rows, which cuts `lance_small` to 750
  requests, does not apply. The remaining time gap at concurrency 64, up to about 0.3 s, is the
  same as for `lance_small` and sits on the client side, in the Python store.
- **Blob reads now use as many threads as Zarr's concurrency.** The store used a fixed 16-thread
  pool before. At concurrency 64 that took `lance_sharded_blob` from 2.42 s to 2.12 s on the AOIs,
  against 1.77 s for sharded Zarr.

### Through LanceDB Enterprise

These numbers were measured with an earlier, unbatched `LanceDBStore` (lancedb 0.40.0). It opened a
remote `BlobFile` handle for every row when the store opened and sent one REST request per byte range,
each served by the query node. The current store sizes blobs from one descriptor scan and reads ranges
with the batched `fetch_blob_ranges`, so a rerun will not reproduce them. Concurrency 64, with
the in-Lance `lance_small` table run in the same session for contrast
([results/run_enterprise_c64_ref_small.json](results/run_enterprise_c64_ref_small.json),
[results/run_enterprise_c64_ref_sharded.json](results/run_enterprise_c64_ref_sharded.json),
[results/run_enterprise_c64_ref_baseline.json](results/run_enterprise_c64_ref_baseline.json)):

| Table | Workload | Cold | Disk | Memory | Direct |
|---|---|---|---|---|---|
| `lance_ref_small` | 20 AOIs | 2.07 s | 2.01 s | 1.97 s | 1.27 s |
| `lance_ref_small` | 128 patches | 6.41 s | 6.41 s | 6.44 s | 3.45 s |
| `lance_ref_small` | one full date | 0.32 s | 0.35 s | 0.33 s | 0.22 s |
| `lance_ref_sharded` | 20 AOIs | 3.95 s | 2.95 s | 2.95 s | 2.03 s |
| `lance_ref_sharded` | 128 patches | 12.90 s | 12.74 s | 12.84 s | 6.46 s |
| `lance_ref_sharded` | one full date | 0.18 s | 0.16 s | 0.16 s | 0.13 s |
| `lance_small`, bytes in Lance | 20 AOIs | 2.17 s | 0.60 s | 0.53 s | 1.31 s |
| `lance_small`, bytes in Lance | 128 patches | 3.95 s | 0.42 s | 0.35 s | 3.52 s |
| `lance_small`, bytes in Lance | one full date | 0.55 s | 0.11 s | 0.10 s | 0.20 s |

- **Referenced bytes get no cache.** Cold, disk-warm and memory-warm reads take the same time. On this
  release blob byte ranges go through the query node's blob route, not the plan executor; from v1.13
  they go through the plan executor, which still does not cache external references.
- **Each range cost more than a direct read.** A request did a descriptor take and then the
  object read, so sequential reads such as the patches, two per window for shards, take about twice
  as long as direct. The batched ranges shipped in v1.13 (ENT-3100) cover referenced data too; the
  caching shipped with them (ENT-3108) does not.
- **Opening was slow for many rows.** Opening a remote handle for each of `lance_ref_small`'s 3,074
  rows took about 18 s. Opening is outside the timings above, and no results file for it is committed.

### Is Blob V2 cached through Enterprise, when the bytes are stored in Lance?

No. [bench/diag_enterprise_blob_cache.py](bench/diag_enterprise_blob_cache.py) runs Enterprise
with a counting latency proxy between both processes and MinIO, restarts the plan executor with
empty caches, and reads each workload twice
([results/diag_enterprise_blob_cache.txt](results/diag_enterprise_blob_cache.txt)):

| Table | Workload | Cold pass | Warm pass |
|---|---|---|---|
| `lance_small`, binary column | 128 patches | 920 requests, 4.49 s | 0 requests, 0.37 s |
| `lance_small`, binary column | one full date | 538 requests, 0.68 s | 0 requests, 0.10 s |
| `lance_sharded_blob`, Blob V2, bytes in Lance | 128 patches | 574 requests, 12.81 s | 574 requests, 12.62 s |
| `lance_sharded_blob`, Blob V2, bytes in Lance | one full date | 8 requests, 0.13 s | 8 requests, 0.13 s |
| `lance_ref_sharded`, Blob V2, external references | 128 patches | 574 requests, 12.97 s | 574 requests, 12.66 s |
| `lance_ref_sharded`, Blob V2, external references | one full date | 8 requests, 0.13 s | 8 requests, 0.13 s |

The query node serves blob byte ranges itself, so the plan executor's cache never sees them,
whether the blob bytes live in Lance or elsewhere. Each range costs two object-store requests,
287 ranges sending 574, which is why these reads take about twice as long as direct. Only
binary (`large_binary`) and tensor columns get the cache on that release.

**Update, v1.14.0 (2026-11-18).** ENT-3108 and ENT-3100 shipped in v1.13.0: blob reads run on the
plan executor, and `POST /v1/table/{id}/fetch_blob_ranges` batches up to 1,024 ranges or 64 MiB
(SDK `fetch_blob_ranges`, lancedb 0.42.0-beta.13 and later). The same diagnostic against v1.14.0
(the Linux build under Docker's x64 emulation, so compare requests, not times; SDK 0.40, so one
request per range). No results file for this table is committed:

| Table | Workload | Cold pass | Warm pass |
|---|---|---|---|
| `lance_small`, binary column | 128 patches | 748 requests | 0 requests, 0.97 s |
| `lance_sharded_blob`, bytes in Lance | 128 patches | 1,182 requests | **0 requests**, 6.70 s |
| `lance_sharded_blob`, bytes in Lance | one full date | 532 requests | **0 requests**, 0.12 s |
| `lance_ref_sharded`, external references | 128 patches | 287 requests | 287 requests, 10.48 s |

Bytes stored in Lance are now cached. Cold reads go through the plan executor's 32 KiB disk-cache
pages (532 requests for a full date, against 8 before; `--disk-cache-page-size` applies). External
references bypass every cache by design, but their descriptors are now cached, so each range costs
one storage request instead of two. Warm blob reads were still slower than `large_binary` because this
client sent each range as its own HTTP request. `LanceDBStore` now uses the batched endpoint, which is
meant to close that and is not measured here.
Times on real S3 are in [Real S3 in region, through v1.14.0](#real-s3-in-region-through-v1140).

With lancedb 0.42.0-beta.20 against v1.14.0, the SDK alone (no pylance) creates a table with a
Blob V2 column, adds blobs, returns descriptors from queries, fetches whole values, reads ranges
from blob file handles and in batches (`fetch_blob_ranges`), updates rows, replaces a blob with
`merge_insert`, and deletes rows. An external reference added through the SDK is accepted under a
base registered on the table, here an S3 path apart from the server's root, and refused outside it
("Remote tables only support external blobs under registered storage bases").

## Chunk offsets in the table (append-only sources only)

[lance_zarr/references.py](lance_zarr/references.py) builds a reference table from any Zarr v3
store (`reference_zarr`) and brings it up to date after the store grows (`update_references`).
Metadata documents are copied inline; everything else is a Blob V2 external reference. The
`offsets` flag decides how much of each shard's layout goes into the table. `"per_shard"` and
`"per_chunk"` need sharding to be a sharded array's only codec: with a codec before or after it, such
as a transpose or whole-shard compression, they raise `ValueError`, and only `"none"` works:

| `offsets` | Rows | What a sharded read does |
|---|---|---|
| `"none"` (default) | one per object | zarr reads the shard index from the object, then the chunks |
| `"per_shard"` | one per object, plus the shard index (`shard_index`, `chunk_offsets`, `chunk_lengths`) | the store answers the index read from the table, then zarr reads the chunk ranges |
| `"per_chunk"` | one per inner chunk, referencing its byte range in the shard | metadata (consolidated too) rewritten as unsharded: one ranged read per chunk, no index |

> **Caveat.** `"per_shard"` and `"per_chunk"` read chunk offsets once, at build or update time.
> They stay correct only while referenced objects are never modified in place. Appending (a new
> date writes new shard objects, and `zarr.json` is re-copied) is safe; rewriting an existing shard
> is not: stored offsets would point at the wrong bytes, and no checksum covers a chunk read.
> `update_references` raises `SourceChangedError` when a referenced object's size has changed,
> which catches most rewrites but not one that keeps the size. Use these modes for append-only
> stores only.

[tests/test_references.py](tests/test_references.py) checks every mode against the source, an
append followed by an update (the old version still reads the original dates), and the refusal
after an in-place rewrite.

Layouts `lance_ref_sharded` (`"none"`), `lance_ref_shard_rows` and `lance_ref_chunk_rows` reference
`zarr_sharded` (48 shards of 64 chunks).
[bench/diag_reference_offsets.py](bench/diag_reference_offsets.py) counts object-store requests
behind a 20 ms proxy, concurrency 64
([results/diag_reference_offsets.txt](results/diag_reference_offsets.txt)):

| Layout | Table | Open | 20 AOIs | 128 patches | One full date |
|---|---|---|---|---|---|
| `zarr_sharded` | – | 3 req | 696 req, 193 MB, 2.55 s | 287 req, 36.5 MB, 6.81 s | 4 req, 0.12 s |
| `"none"` | 50 rows, 10 KB | 5 req | 696 req, 193 MB, 1.82 s | 287 req, 36.5 MB, 6.87 s | 4 req, 0.16 s |
| `"per_shard"` | 50 rows, 79 KB | 8 req | **384 req**, 193 MB, 1.35 s | **147 req**, 36.3 MB, 3.43 s | **4 req**, 0.13 s |
| `"per_chunk"` | 3,074 rows, 154 KB | 8 req | 1,334 req, **93 MB**, 1.36 s | 265 req, **19.4 MB**, 3.54 s | 256 req, 0.20 s |

Through Enterprise (release 2026-10-06, the demo's server; references are uncached on every release),
measured with the earlier unbatched client (lancedb 0.40.0). No results file for this table is
committed:

| Layout | Open | 20 AOIs | 128 patches | One full date |
|---|---|---|---|---|
| `ent_ref_sharded` (`"none"`) | 1.1 s | 2.99 s | 13.55 s | 0.16 s |
| `ent_ref_shard_rows` | **0.8 s** | 1.96 s | 7.12 s | 0.16 s |
| `ent_ref_chunk_rows` | 17.9 s | 2.05 s | 6.87 s | 0.34 s |

- Both offset modes halve the small-window reads, because the shard-index round trip disappears.
- `"per_shard"` sends the fewest requests on every workload: zarr still merges neighbouring chunk
  ranges inside a shard, and whole-shard reads stay one request. It keeps the source's metadata
  unchanged, so tools see the same array, and it opens fast through Enterprise.
- `"per_chunk"` reads only the bytes it needs (zarr's merging over-reads gaps in the sharded
  layouts), but sends one storage request per chunk and has 64 times the rows. The 18 s open through
  Enterprise is the earlier client opening a blob handle per row; the current store reads all
  descriptors in one scan instead, not re-measured. It is the layout to pick when each chunk should be a
  queryable row with its own columns.
- Default to `"per_shard"` when the flag is on.

## Real S3 in region, through v1.14.0

The sharded and referenced layouts again, on AWS. One m8g.2xlarge EC2 instance (Graviton4) in the
bucket's region ran the benchmark client and LanceDB Enterprise v1.14.0: the Linux arm64 CLI build,
a query node plus one plan executor with the cache sizes above. The server's root was in the same S3
bucket, with no added latency. The client was the earlier unbatched one on lancedb 0.40.0, which read
blob byte ranges one per request, so the Blob V2 and reference times through Enterprise do not include
the batching `LanceDBStore` does now. Concurrency 64, median of 2
([results/run_enterprise_c64_aws_v114.json](results/run_enterprise_c64_aws_v114.json)). The v1.14
plan executor has no metrics endpoint, so this run gives times only. Request counts depend on the
access pattern, not the store; the MinIO tables above have them.

| Table | Workload | Cold | Disk | Memory | Direct |
|---|---|---|---|---|---|
| `lance_small`, `large_binary` | 20 AOIs | 10.03 s | 1.03 s | 0.80 s | 1.52 s |
| `lance_small`, `large_binary` | 128 patches | 5.88 s | 0.76 s | 0.58 s | 3.65 s |
| `lance_small`, `large_binary` | one full date | 1.97 s | 0.22 s | 0.14 s | 0.26 s |
| `lance_sharded_blob`, Blob V2 bytes in Lance | 20 AOIs | 15.85 s | 1.35 s | 1.26 s | 1.87 s |
| `lance_sharded_blob`, Blob V2 bytes in Lance | 128 patches | 13.38 s | 5.92 s | 5.66 s | 6.50 s |
| `lance_sharded_blob`, Blob V2 bytes in Lance | one full date | 1.78 s | 0.11 s | 0.08 s | 0.13 s |
| `lance_ref_sharded`, `"none"` | 20 AOIs | 2.28 s | 2.11 s | 2.24 s | 1.81 s |
| `lance_ref_sharded`, `"none"` | 128 patches | 9.15 s | 9.05 s | 9.36 s | 6.41 s |
| `lance_ref_sharded`, `"none"` | one full date | 0.11 s | 0.16 s | 0.11 s | 0.11 s |
| `lance_ref_shard_rows`, `"per_shard"` | 20 AOIs | 1.34 s | 1.30 s | 1.19 s | 1.20 s |
| `lance_ref_shard_rows`, `"per_shard"` | 128 patches | 3.75 s | 3.75 s | 3.76 s | 3.51 s |
| `lance_ref_shard_rows`, `"per_shard"` | one full date | 0.17 s | 0.10 s | 0.12 s | 0.13 s |
| `lance_ref_chunk_rows`, `"per_chunk"` | 20 AOIs | 1.89 s | 1.66 s | 1.58 s | 1.54 s |
| `lance_ref_chunk_rows`, `"per_chunk"` | 128 patches | 4.13 s | 3.86 s | 3.75 s | 3.57 s |
| `lance_ref_chunk_rows`, `"per_chunk"` | one full date | 0.22 s | 0.32 s | 0.30 s | 0.26 s |
| `zarr_sharded`, plain objects | 20 AOIs | – | – | – | 1.38 s |
| `zarr_sharded`, plain objects | 128 patches | – | – | – | 6.44 s |
| `zarr_sharded`, plain objects | one full date | – | – | – | 0.09 s |

- **The 20 ms MinIO rig predicted in-region S3.** Against the rig's run of the same layouts
  ([results/run_s3_c64_offsets.json](results/run_s3_c64_offsets.json)), direct reads of the 128
  sequential patches came within about 10% for every layout (sharded Zarr 6.44 s against 7.11 s,
  `"none"` 6.41 s against 6.98 s, `"per_shard"` 3.51 s against 3.85 s, `"per_chunk"` 3.57 s against
  3.63 s). The bandwidth-heavy AOIs ranged from 23% faster to 17% slower than the rig.
- **Append-only Zarr with `"per_shard"` offsets reads faster through Enterprise than the same Zarr
  read directly.** 128 patches took 3.75 s through v1.14 against 6.44 s for sharded Zarr on its own,
  and the AOIs 1.19 to 1.34 s against 1.38 s, with every chunk byte still in the Zarr objects. The
  stored shard index saves one S3 round trip per window; Enterprise adds at most about 0.25 s over
  reading the same table directly.
- **References stay uncached, by design.** Cold, disk-warm and memory-warm times match for all three
  reference tables. `"per_chunk"` was about 0.4 s slower than `"per_shard"` on the AOIs and level on
  the patches, so `"per_shard"` stays the default.
- **Blob V2 bytes in Lance are cached on v1.14, but this client sent each range as its own request.** Warm,
  `lance_sharded_blob` beat its direct reads on the AOIs (1.26 s against 1.87 s) and on a full date
  (0.08 s against 0.13 s). The 128 patches, two sequential ranges per window, took 5.66 s: about
  22 ms per cached range, against about 4.5 ms per window for a warm `large_binary` take. Small
  chunks stay faster in a `large_binary` column.
- **Cold reads of data stored in Lance are much slower through Enterprise on S3.** `lance_small` took
  10.03 s for the cold AOIs against 1.52 s direct; on the rig, release 2026-10-06 took 3.35 s against
  1.28 s. The 32 KiB disk-cache pages described above are the likely cause: on the demo app's region
  below, 1 MiB pages cut a cold pass from 159 s to 42 s. This table was not rerun with 1 MiB pages.

### The demo app's region: 3,775 km² over 5 years, referenced or copied

The Earth Embeddings demo app keeps its rasters in a Lance table of Zarr keys: a 61.44 km square in
UTM zone 20S near Buritis, Rondônia, at 10 m, for 2018, 2019, 2021, 2023 and 2025. The app's own
download scripts (not in this repo) rebuilt that table on the instance above, and
[bench/real_region.py](bench/real_region.py) put it on S3 three ways, read through the same v1.14.0
server. The results files do not record the client SDK version:

- `zarr_ee`: plain Zarr v3, the app's chunks inside shards of 8 × 8 chunks.
- `lance_ref_ee`: a `"per_shard"` reference table over `zarr_ee`, with Blob V2 external references
  under a registered base.
- `lance_ee`: the app's table copied as is, one row per chunk in a binary column. Read directly, it
  finds keys the way the app does, with `key_lookup="index"`: one `key IN (...)` query per batch,
  answered by the table's BTREE on `key`. Through Enterprise, `LanceDBStore` scans the keys and row
  IDs once when it opens, outside the timing, so every timed read is a take by row ID and touches
  no index.

| Array | Shape | Chunk | Shard in `zarr_ee` |
|---|---|---|---|
| `tessera/embeddings`, int8 | 5 × 6,144 × 6,144 × 128 | 64 × 64 px | 512 × 512 px |
| `tessera/scales`, float32 | 5 × 6,144 × 6,144 | 64 × 64 px | 512 × 512 px |
| `sentinel2/rgb`, uint8 | 5 × 6,144 × 6,144 × 3 | 128 × 128 px | 1,024 × 1,024 px |
| `worldcover/class`, uint8 | 6,144 × 6,144 | 256 × 256 px | 2,048 × 2,048 px |

| Layout | Objects on S3 | Size |
|---|---|---|
| `zarr_ee` | 1,643 | 23.28 GB |
| `lance_ref_ee` | 3 | 2.35 MB |
| `lance_ee` | 168 | 23.29 GB |

The workloads follow the app:

- **Evidence, 20 hits**: for each hit in turn, a 256 × 256 px window of true colour, embeddings
  and scales for each of the 5 years, then land cover. 320 array reads, one after another.
- **Heatmap**: embeddings and scales for a 1,024 × 1,024 px window of one year.
- **Basemap**: one year of true colour at every 6th pixel, which touches all 2,304 chunks of the
  year.

Concurrency 64, median of 2. The first pass of every layout was checked against the app's table
([results/real_region_c64_aws_v114.json](results/real_region_c64_aws_v114.json)). Cold, Disk and
Memory are through v1.14; Direct reads the same layout from S3 without the server.

| Layout | Workload | Cold | Disk | Memory | Direct |
|---|---|---|---|---|---|
| `zarr_ee` | Evidence | – | – | – | 41.48 s |
| `zarr_ee` | Heatmap | – | – | – | 0.47 s |
| `zarr_ee` | Basemap | – | – | – | 0.55 s |
| `lance_ref_ee` | Evidence | 35.32 s | 35.95 s | 35.78 s | 28.79 s |
| `lance_ref_ee` | Heatmap | 1.15 s | 1.00 s | 0.73 s | 0.37 s |
| `lance_ref_ee` | Basemap | 0.69 s | 0.68 s | 0.63 s | 0.67 s |
| `lance_ee` | Evidence | 158.97 s | 8.06 s | 6.47 s | 40.02 s |
| `lance_ee` | Heatmap | 14.47 s | 0.63 s | 0.37 s | 1.24 s |
| `lance_ee` | Basemap | 10.49 s | 1.15 s | 0.92 s | 8.25 s |

- **The reference table removes the second copy.** 2.35 MB of references stand in for 23.29 GB of
  copied chunks, 0.01% of the pixel bytes. Keeping the Zarr and a Lance copy stores every pixel
  twice; keeping the Zarr and the references stores it once.
- **Uncached, the references are the fastest of the three.** The evidence windows took 28.8 s read
  directly through the references, against 41.5 s for the Zarr itself, which reads each shard's
  index before its chunks, and 40.0 s for the Lance copy. Through v1.14 the references took 35.3 to
  35.9 s at every cache state: about 22 ms per read over direct, and still faster than plain Zarr.
- **What the copy buys is the cache: about 5.5 times on repeated reads.** Warm through v1.14, the
  copy read the evidence windows in 6.5 s from memory and 8.1 s from disk, against 35.8 s for the
  references. External references are never cached, so this is the gap that caching external Blob
  V2 reads would close.
- **Cold, the copy is by far the slowest with the default 32 KiB disk-cache pages, and 1 MiB pages
  fix most of it.** The first evidence pass through v1.14 took 159 s, 4.5 times the references and
  4 times reading the copy directly. The same pass with `--disk-cache-page-size 1048576` on the plan
  executor took 42 s
  ([results/real_region_c64_aws_v114_page1m.json](results/real_region_c64_aws_v114_page1m.json)):

  | `lance_ee` through v1.14 | Cold, 32 KiB | Cold, 1 MiB | Disk, 32 KiB | Disk, 1 MiB | Memory, 32 KiB | Memory, 1 MiB |
  |---|---|---|---|---|---|---|
  | Evidence | 158.97 s | 42.15 s | 8.06 s | 8.55 s | 6.47 s | 6.20 s |
  | Heatmap | 14.47 s | 1.67 s | 0.63 s | 0.78 s | 0.37 s | 0.37 s |
  | Basemap | 10.49 s | 2.25 s | 1.15 s | 1.60 s | 0.92 s | 0.91 s |

  Cold reads got 3.8 to 8.6 times faster, warm disk reads 0.15 to 0.5 s slower (each hit reads a
  whole 1 MiB page from local disk), and memory reads did not change. That confirms the 32 KiB
  disk-cache split described above as the cause, on real S3, without the request counts the v1.14
  plan executor cannot give. Even at 1 MiB the cold evidence pass was about 20% slower than the
  uncached references (35.3 s), so a cache for external references has to fetch misses in wide
  reads, or the first read of referenced data becomes slower than it is uncached today.
- **Key-index lookups are slow for whole-year reads without the server.** Read directly with the
  app's `key IN (...)` lookups, the Lance copy took 8.25 s for the basemap's 2,304 chunks, against
  0.55 s for the 36 Zarr shards that hold them and 0.67 s through the references. Through v1.14,
  with row-ID takes and a warm cache, the copy took 0.92 s. The direct column for `lance_ee` uses
  different lookups from the Enterprise columns, so the two do not isolate the cache.

To rerun: `python bench/real_region.py export <app arrays.lance>`, copy the app's table to the
`lance_ee` location with `aws s3 sync`, then `python bench/real_region.py refs` and
`python bench/real_region.py run --truth <app arrays.lance>`.

## Millions of chunks: reading one without the whole manifest

Icechunk's documentation warns that for arrays past about a million chunks, "requesting even a
single chunk will require downloading the entire manifest," unless the manifest is split by a
splitting configuration chosen per array and dimension.
[bench/manifest_scale.py](bench/manifest_scale.py) measures that against Lance. Each array is
100 dates of uint8 chunks of 32 × 32 with no compression, at 10,000, 102,400, 1,000,000 and
9,985,600 chunks, with the same chunk bytes written to:

- an Icechunk repository, committed unsplit and re-split with `rewrite_manifests` on three
  branches: by time (every 10 dates), by space (10 × 10 chunk tiles holding every date), and
  on every axis (every 10 chunks);
- a Lance table with one row per Zarr key and a BTREE on `key`, read through `LanceStore` with
  the key map built at open and with `key_lookup="index"`, and through LanceDB Enterprise with
  `LanceDBStore(key_lookup="index")`.

Every read runs in a new process, so nothing is cached client-side, through the counting proxy
with 20 ms per response. Times are the median of three runs and include opening the store and
the array. Enterprise reads MinIO through the same proxy; "cold" restarts the plan executor with
empty caches, "warm" is a new client process after a cold one. Every read was checked against the
bytes written. The 10-million-chunk array was built for Lance only: Icechunk writes one object per
chunk, and the 1-million-chunk repository already took 17 minutes and 1,001,129 objects to write
on this rig ([results/build_manifest_scale.json](results/build_manifest_scale.json)). The Lance BTREE
rows were measured when one query returned keys and values together; `LanceStore` now looks up the
keys first and fetches the values by row ID, which has not been re-measured here.

**The first chunk from a new process**: seconds, object-store requests, MB
([results/manifest_scale.json](results/manifest_scale.json), [10M](results/manifest_scale_10m.json),
[Enterprise](results/manifest_scale_enterprise.json), [Enterprise 10M](results/manifest_scale_enterprise_10m.json)):

| Layout | 10,000 chunks | 102,400 | 1,000,000 | 9,985,600 |
|---|---|---|---|---|
| Icechunk, unsplit | 0.12 s, 7, 0.21 MB | 0.14 s, 7, 1.92 MB | 0.26 s, 8, 18.5 MB | not built |
| Icechunk, split by time | 0.12 s, 7, 0.03 MB | 0.13 s, 7, 0.20 MB | 0.15 s, 7, 1.85 MB | not built |
| Icechunk, split by space | 0.13 s, 7, 0.21 MB | 0.14 s, 7, 0.21 MB | 0.14 s, 7, 0.21 MB | not built |
| Icechunk, split on every axis | 0.12 s, 7, 0.03 MB | 0.15 s, 7, 0.03 MB | 0.30 s, 7, 0.06 MB | not built |
| Lance, key map at open | 0.21 s, 8, 0.17 MB | 0.24 s, 9, 0.95 MB | 0.38 s, 13, 8.4 MB | 2.73 s, 76, 90.2 MB |
| Lance, BTREE | 0.29 s, 12, 0.32 MB | 0.30 s, 18, 0.23 MB | 0.33 s, 20, 0.26 MB | 0.37 s, 25, 0.46 MB |
| Enterprise, BTREE, cold | 0.44 s, 22, 0.22 MB | 0.55 s, 35, 0.71 MB | 0.58 s, 46, 1.04 MB | 0.67 s, 60, 1.47 MB |
| Enterprise, BTREE, warm | 0.22 s, 8, 0.01 MB | 0.22 s, 8, 0.01 MB | 0.22 s, 8, 0.01 MB | 0.23 s, 8, 0.01 MB |

**Three reads at 1,000,000 chunks** (Lance and Enterprise also at 9,985,600):

| Layout | First chunk | 100 random chunks | One pixel, all 100 dates |
|---|---|---|---|
| Icechunk, unsplit | 0.26 s, 8, 18.5 MB | 0.29 s, 107, 18.6 MB | 0.29 s, 107, 18.6 MB |
| Icechunk, split by time | 0.15 s, 7, 1.85 MB | 0.21 s, 115, 18.6 MB | 0.23 s, 115, 18.6 MB |
| Icechunk, split by space | 0.14 s, 7, 0.21 MB | 0.23 s, 170, 13.0 MB | 0.21 s, 106, 0.37 MB |
| Icechunk, split on every axis | 0.30 s, 7, 0.06 MB | 0.36 s, 202, 2.17 MB | 0.38 s, 115, 0.41 MB |
| Lance, key map at open | 0.38 s, 13, 8.4 MB | 0.40 s, 18, 11.1 MB | 0.43 s, 19, 11.2 MB |
| Lance, BTREE | 0.33 s, 20, 0.26 MB | 0.40 s, 113, 9.9 MB | 0.50 s, 178, 11.0 MB |
| Lance, BTREE, 10M chunks | 0.37 s, 25, 0.46 MB | 0.57 s, 514, 9.4 MB | 0.66 s, 615, 8.0 MB |
| Enterprise, BTREE, cold | 0.58 s, 46, 1.04 MB | 0.89 s, 466, 15.1 MB | 1.00 s, 590, 19.2 MB |
| Enterprise, BTREE, warm | 0.22 s, 8, 0.01 MB | 0.26 s, 8, 0.01 MB | 0.23 s, 8, 0.01 MB |
| Enterprise, BTREE, warm, 10M chunks | 0.23 s, 8, 0.01 MB | 0.26 s, 8, 0.01 MB | 0.24 s, 8, 0.01 MB |

What the numbers say:

- **An unsplit Icechunk manifest grows with the array, and every new process reads all of it.**
  0.21, 1.92 and 18.5 MB before the first chunk, about 18 bytes per chunk. At that rate a
  10-million-chunk array would need about 185 MB; on this rig 18.5 MB added about 0.12 s, so that
  would be about 1.2 s more per process (a projection; that repository was not built).
- **Splitting fixes it for the reads the split matches.** Split by space, any one chunk costs
  0.21 MB, but 100 scattered chunks pull 13 MB of manifests. Split by time, one pixel's history
  pulls every split. Splitting on every axis keeps all three reads small, at 1,000 manifests and
  up to 202 requests for 100 chunks, and a slower open (0.25 s at 1 million chunks).
- **The BTREE needs no setting, and its cost stays flat.** The first chunk read 0.32, 0.23, 0.26
  and 0.46 MB across a thousandfold growth in chunks. It is not faster than Icechunk from a cold
  process on this rig: the first chunk takes 12 to 25 requests through Lance against Icechunk's
  7 or 8, most of them opening the dataset, the index and the data files, so at 20 ms a request
  the BTREE path costs about 0.3 s. Lance's own counters
  report 3 requests to resolve `zarr.json` and 2 per chunk (no results file for these counters is
  committed); the rest are file opens.
- **A point lookup reads a whole BTREE page.** Pages hold 4,096 keys, about 100 KB, so 100
  scattered chunks read about 10 MB of index pages. That cost follows the number of lookups, not
  the size of the array.
- **The key map at open behaves like an unsplit manifest**: 90 MB and 2.7 s at 10 million
  chunks. Lance's key column is about half the size of Icechunk's manifest for the same array.
- **Through Enterprise, the cost of finding a chunk disappears once the cache is warm.** The BTREE
  pages and rows stay in the plan executor's cache, shared by every reader. A new process read one
  chunk in 10 ms, 100 scattered chunks in 40 to 50 ms and a 100-date pixel history in 20 ms, with no
  object-store requests, the same at 10 thousand and 10 million chunks. Icechunk caches manifests
  in the process, so a new worker or agent process fetches them again. Opening through Enterprise
  costs about 0.2 s and 8 small object-store requests at any size; a 60-second read-consistency
  interval did not change that ([results](results/manifest_scale_enterprise_weak.json)).
- **Cold reads through Enterprise are the slowest here.** The plan executor's disk cache fetches
  misses in 32 KiB requests, the issue described above: 466 requests for 100 random chunks at
  1 million chunks.

Two changes in the stores came out of this. `LanceStore` opens its dataset once instead of twice,
and a read-only `LanceDBStore` no longer lists the database's tables to check that its table
exists. The query node answers that listing from object storage, and dropping it cut a warm open
from 18 requests to 8 (no results file for the earlier count is committed).

The chunks here are 1 KB so that 10 million fit on a laptop, which makes every chunk read pure
latency and flatters layouts that pack chunks into few objects; real chunks are hundreds of times
larger. The manifest and index bytes do not depend on chunk size.

## Lance gaps and development paths

### Fixed-size lists are not compressed in format 2.2

All Lance data here is file format 2.2, the pylance 13 default and the format Blob V2 requires.
Format 2.2 does compress: scalar columns get bitpacking or zstd, and binary or string values get
per-value compression. Fixed-size lists, the type a tensor or chip column uses, are the
exception. In the 2.2 strategy (`rust/lance-file/src/versions/v2_2/compression.rs`, identical at
the v13.0.0 tag):

- Full-zip, used for wide values such as a whole chip, stores fixed-width and fixed-size-list
  values raw (`try_raw_per_value`). Compression applies only to variable-width values.
- Mini-block, used for narrow values, wraps general compression only around plain fixed-width
  columns (`finalize_miniblock_compressor`). A fixed-size list goes to a raw encoder.
- Mini-block also rejects values wider than about 8 KiB, so a chip cannot use it at all.
- The 2.3 strategy handles fixed-size lists the same way.

Measured on 200 smooth 14 × 64 × 64 uint16 chips, 114,688 bytes each, always the same pixels
([bench/diag_wide_fsl_compression.py](bench/diag_wide_fsl_compression.py)):

| How the pixels are stored | Size relative to raw |
|---|---|
| Blosc zstd with byte shuffle, per chip, as Zarr writes them | 0.59 |
| One chip per row as a fixed-size list, default or zstd requested | 1.00 |
| One chip per row as a fixed-size list, mini-block with zstd | write fails: value too wide for mini-block |
| One chip per row as binary, default or zstd requested | 0.78 |
| 8-value fixed-size list per row, default or zstd requested | 1.00 |
| One uint16 per row, default or zstd requested | 0.76 |

Storing chips as binary is a workaround available today, at 0.78 of raw. Blosc does better
because it shuffles bytes before zstd, which suits uint16 rasters, and Lance's per-value path
has no shuffle step. The development path is per-value compression for fixed-width and
fixed-size-list data, tracked in
[lance-format/lance#5021](https://github.com/lance-format/lance/issues/5021), ideally with a
byte-shuffle option. Until then the tensor view stores about 1.7 times the bytes of
Blosc-compressed Zarr.

### `read_blob_ranges` re-reads blob descriptors on every call

Each call first fetches the descriptor page for the requested rows, then the payload ranges.
That is two sequential requests for a read that needs one
([bench/diag_blob_paths.py](bench/diag_blob_paths.py)):

| Call | Requests per call | Median time |
|---|---|---|
| `Dataset.read_blob_ranges`, one suffix range | 2 | 46.5 ms |
| `Dataset.read_blob_ranges`, 4 ranges in one blob | 5 | 50.0 ms |
| `BlobFile.read_range` on a handle opened earlier, one range | 1 | 23.7 ms |
| `BlobFile.read_ranges` on a handle opened earlier, 4 ranges | 4 | 25.9 ms |

Zarr sharding makes two dependent reads per window, shard index then chunks, so this turned two
round trips into four. With `read_blob_ranges`, the patch workload took 12.8 s against 6.6 s for
sharded Zarr. With handles opened at load it takes 6.8 s. The batch API still wins for bulk reads
that merge many ranges across blobs, as measured in
[lance-format/lance#7864](https://github.com/lance-format/lance/pull/7864). Development paths:
cache descriptors in the dataset's metadata cache, or let callers pass descriptors they already
hold. No issue exists for this yet.

### Fixed in this repo, no Lance change needed

- **Blob sizes.** The first version looked up sizes with `take_blobs` before every ranged batch,
  which added another sequential request: the patch workload took 19.0 s. The handles opened at
  load carry the sizes. Scanning a Blob V2 column also returns its descriptors (kind, position,
  size) without payloads.
- **Thread splitting.** An earlier run on moto, a Python S3 mock, suggested Lance sent per-row
  requests almost one at a time, so the store split batches across 16 threads. moto serves a
  64 KB range from a 210 MB object in about 22 ms against 2 to 3 ms for small objects, which is
  what slowed those reads. On MinIO, Lance's requests run in parallel, and the thread split
  changed the small-chunk and tensor workloads by under 5%, so it was removed. The moto results
  are kept as `results/run_s3_moto_*_INVALID.json`. No results file for the moto range timings or the
  thread-split comparison is committed.

## Caveats

- The data is synthetic everywhere except the demo app's region, which holds real Sentinel-2 and
  TESSERA data. Real reflectance and real embeddings compress differently.
- The MinIO rig is one machine, MinIO in Docker, injected latency, and a 200 MB/s bandwidth ceiling.
  Its numbers are not S3 measurements. Only the results under "Real S3 in region, through v1.14.0",
  the demo app's region included, were measured on S3, from one instance in the bucket's region.
- Reads only, one client. No concurrent writers, no commit conflicts, no compaction.
- `LanceTensorStore` is read-only and stores chips uncompressed.
- The Enterprise runs put the client, query node and plan executor on one machine, so no network
  sits between the client and the server, and one plan executor holds every page.
- `LanceStore` opens a Blob V2 handle for every row at load by default. That suits shard-sized rows, a few
  thousand per array. A store with millions of rows would open handles lazily or bound them.
- The dual-table demo covers one 512 × 512 region. It shows the mechanisms work. It does not
  show how they scale to the billions of rows a per-pixel table would hold.

## Reproduce

```bash
uv sync
uv run pytest -q tests                        # conformance and tensor view
uv run python tests/smoke.py                  # versions and tags
uv run python demo/dual_table.py              # writes results/dual_table.json

cd bench
uv run python build.py --target local
uv run python run.py --target local --repeats 3 --concurrency 10

bash ../scripts/s3_up.sh                      # MinIO on :19000, toxiproxy on :19001
uv run python build.py --target s3
uv run python run.py --target s3 --repeats 2 --concurrency 10
uv run python run.py --target s3 --repeats 2 --concurrency 64
uv run python report.py build_local.json run_local_c10.json run_s3_c10.json run_s3_c64.json

# request counts: a counting proxy on :19002 in front of MinIO
PROXY_COUNT_FILE=../results/proxy_counts_minio.txt \
  uv run python ../scripts/latency_proxy.py --listen 127.0.0.1:19002 --upstream 127.0.0.1:19000 --jitter 0 &
PROXY_COUNT_FILE=../results/proxy_counts_minio.txt uv run python diag_workload_requests.py \
  http://localhost:19002 zarr_sharded lance_sharded_blob icechunk_small lance_small lance_tensor

# through LanceDB Enterprise (needs ~/dev/lancedb-cli-helpers for the lancedb binary)
bash ../scripts/enterprise.sh start           # REST on :47410, database zarr
uv run python run_enterprise.py --concurrency 64
uv run python run_enterprise_writes.py --writers 1 4

# plain Zarr referenced in place
uv run python ../demo/reference_zarr.py      # local: correctness, size, re-index after an append
uv run python build.py --target s3 --layouts zarr_small lance_ref_small lance_ref_sharded --tag _minio_ref
uv run python run.py --target s3 --repeats 2 --concurrency 64 --tag _minio_ref --layouts \
  icechunk_small zarr_small lance_small lance_ref_small zarr_sharded lance_sharded_blob lance_ref_sharded
uv run python run_enterprise.py --layouts ent_ref_small lance_ref_small --tag _ref_small

# real S3, from an instance in the bucket's region (credentials from the environment or instance role)
export S3_ENDPOINT= S3_DIRECT= S3_PROXY= S3_BUCKET=<bucket> S3_REGION=<region> S3_PREFIX=zarr-bench/
export ROOT_URI=s3://<bucket>/zarr-bench LANCEDB_CLI_TAG=v1.14.0
uv run python build.py --target s3 --tag _aws_v114 --layouts zarr_sharded lance_small lance_sharded_blob \
  lance_ref_sharded lance_ref_shard_rows lance_ref_chunk_rows
bash ../scripts/enterprise.sh stop            # a running server keeps its old root and version
bash ../scripts/enterprise.sh start
uv run python run_enterprise.py --concurrency 64 --repeats 2 --tag _aws_v114 --layouts \
  ent_small ent_sharded_blob ent_ref_sharded ent_ref_shard_rows ent_ref_chunk_rows \
  lance_small lance_sharded_blob lance_ref_sharded lance_ref_shard_rows lance_ref_chunk_rows zarr_sharded
bash ../scripts/enterprise.sh stop
unset S3_ENDPOINT S3_DIRECT S3_PROXY S3_BUCKET S3_REGION S3_PREFIX ROOT_URI LANCEDB_CLI_TAG  # back to MinIO

# millions of chunks: Icechunk manifests against Lance key lookups (the 1M Icechunk build takes ~17 min)
uv run python manifest_scale.py build 10000 100000 1000000
uv run python manifest_scale.py build --lance-only 10000000
PROXY_COUNT_FILE=../results/proxy_counts_manifest_scale.txt \
  uv run python ../scripts/latency_proxy.py --listen 127.0.0.1:19002 --upstream 127.0.0.1:19000 &
export PROXY_COUNT_FILE=../results/proxy_counts_manifest_scale.txt
uv run python manifest_scale.py run --proxy http://127.0.0.1:19002 10000 100000 1000000
uv run python manifest_scale.py run --proxy http://127.0.0.1:19002 --layouts lance_map,lance_index \
  --name manifest_scale_10m 10000000
bash ../scripts/enterprise.sh stop && S3_ENDPOINT=http://127.0.0.1:19002 bash ../scripts/enterprise.sh start
uv run python manifest_scale.py run-enterprise 10000 100000 1000000
uv run python manifest_scale.py run-enterprise --name manifest_scale_enterprise_10m 10000000
bash ../scripts/enterprise.sh stop
bash ../scripts/s3_down.sh
```

## Next steps

- Run the small-chunk and Icechunk layouts on real S3 from an in-region instance as well; the
  sharded and referenced layouts are done.
- Compress the tensor view and re-measure: store chips in a binary column (0.78 of raw today),
  store Blosc-compressed chips in a binary column, or use a Lance per-value codec for
  fixed-size lists once #5021 lands.
- File the `read_blob_ranges` descriptor issue on lance-format/lance.
- Repeat the layout comparisons with real Sentinel-2 tiles and real TESSERA embeddings; so far only
  the demo app's region uses real data.
- Add a write path to the tensor view, so Zarr writes land as tensor rows.
- Re-measure the Blob V2 and reference tables through Enterprise with the batched `LanceDBStore`
  (lancedb 0.42), and re-run the cold Enterprise passes on S3 with `--disk-cache-page-size 1048576`.
