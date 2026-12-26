"""A real region on object storage: plain sharded Zarr, a reference table over it, and the same arrays
copied into Lance, read with the access pattern of the Earth Embeddings demo app.

The arrays come from that app's raster store (a Lance table of Zarr keys, `LanceStore`): a 61.44 km
square in UTM zone 20S near Buritis, Rondônia, at 10 m, for 5 years. TESSERA v1.1 embeddings
(year, y, x, 128) int8 with float32 scales, Sentinel-2 true colour (year, y, x, 3) uint8, and ESA
WorldCover 2021 (y, x) uint8.

Layouts:
  zarr_ee        plain Zarr v3, the source's chunks inside shards of 8 x 8 chunks, read directly
  lance_ref_ee   a reference table over zarr_ee (lance_zarr.references, offsets="per_shard"), read directly
  lance_ee       the source table itself copied to object storage (one row per 64 or 128 px chunk)
  ent_ref_ee, ent_ee   the two Lance tables read through LanceDB Enterprise

  python real_region.py export <source arrays.lance>    # writes zarr_ee
  python real_region.py refs                             # writes lance_ref_ee
  python real_region.py sizes
  python real_region.py run --truth <source arrays.lance> [--layouts ...] [--tag ...]

lance_ee is the source directory copied as is (aws s3 sync) to the Lance location of that layout.
S3 settings as in common.py (S3_PROXY / S3_DIRECT "" = AWS with S3_BUCKET, S3_REGION, S3_PREFIX).
"""

import argparse
import itertools
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (
    ENTERPRISE_API_KEY,
    ENTERPRISE_URL,
    LANCE_DB,
    S3_DIRECT,
    S3_PROXY,
    Target,
    build_references,
    s3_objects,
    s3_prefix,
    save,
)

from lance_zarr import LanceDBStore, LanceStore

ENTERPRISE_SH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "enterprise.sh")
ARRAYS = ["sentinel2/rgb", "tessera/embeddings", "tessera/scales", "worldcover/class"]
SHARD_FACTOR = 8  # a shard is 8 x 8 of the source's spatial chunks: 64 inner chunks
HALF = 128        # the app's evidence window: 256 x 256 px, 2.56 km
HITS = 20


def source_store(uri: str) -> LanceStore:
    return LanceStore(uri, read_only=True, value_encoding="binary", key_lookup="index")


def shard_shape(chunks: tuple[int, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """Spatial dimensions (chunks of 64 px or more that do not span the array) grow by SHARD_FACTOR."""
    return tuple(c * SHARD_FACTOR if 64 <= c < s else c for c, s in zip(chunks, shape))


def export(source_uri: str, target: Target, threads: int) -> None:
    src = zarr.open_group(source_store(source_uri), mode="r")
    dst = zarr.open_group(target.zarr_store("zarr_ee", read_only=False), mode="w", zarr_format=3,
                          attributes=dict(src.attrs))
    members = sorted(src.members(max_depth=None), key=lambda m: m[0].count("/"))
    for path, node in members:
        if isinstance(node, zarr.Group):
            dst.create_group(path, attributes=dict(node.attrs))
    for path, arr in members:
        if isinstance(arr, zarr.Group):
            continue
        shards = shard_shape(arr.chunks, arr.shape)
        out = dst.create_array(
            path, shape=arr.shape, dtype=arr.dtype, chunks=arr.chunks, shards=shards if shards != arr.chunks else None,
            filters=arr.filters, serializer=arr.serializer, compressors=arr.compressors, fill_value=arr.fill_value,
            dimension_names=arr.metadata.dimension_names, attributes=dict(arr.attrs))
        step = shards
        origins = list(itertools.product(*[range(0, s, st) for s, st in zip(arr.shape, step)]))

        def copy(origin, arr=arr, out=out, step=step):
            sel = tuple(slice(o, min(o + st, s)) for o, st, s in zip(origin, step, arr.shape))
            out[sel] = arr[sel]

        t0 = time.perf_counter()
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(copy, origins))
        print(f"{path}: {arr.shape} {arr.dtype}, chunks {arr.chunks}, shards {shards}, {len(origins)} writes, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)


def sizes(target: Target) -> dict:
    out = {}
    for layout in ("zarr_ee", "lance_ref_ee", "lance_ee"):
        objects = s3_objects(target.endpoint, s3_prefix(layout))
        out[layout] = {"objects": len(objects), "bytes": sum(objects.values())}
        print(f"{layout:14} {len(objects):8} objects {sum(objects.values()) / 1e9:9.3f} GB", flush=True)
    return out


def open_store(layout: str, target: Target):
    threads = zarr.config.get("async.concurrency")
    if layout.startswith("ent_"):
        return LanceDBStore("lance_" + layout[len("ent_"):], database=LANCE_DB, host=ENTERPRISE_URL,
                            api_key=ENTERPRISE_API_KEY, blob_read_threads=threads)
    if layout == "zarr_ee":
        return target.zarr_store(layout, read_only=True)
    lookup = {"key_lookup": "index"} if layout == "lance_ee" else {}  # as the app opens its store
    return LanceStore(target.lance_uri(layout), read_only=True, storage_options=target.lance_opts(),
                      blob_read_threads=threads, **lookup)


def workloads(shape: tuple[int, ...]) -> dict:
    years, size = shape[0], shape[1]
    centers = np.random.default_rng(0).integers(HALF, size - HALF, size=(HITS, 2))

    def evidence():
        """The app's evidence panel for 20 hits, one after another: true colour, embeddings and scales
        for every year, and land cover, in a 256 x 256 px window."""
        for r, c in centers:
            rows, cols = slice(r - HALF, r + HALF), slice(c - HALF, c + HALF)
            for k in range(years):
                yield "sentinel2/rgb", (k, rows, cols, slice(None))
                yield "tessera/embeddings", (k, rows, cols, slice(None))
                yield "tessera/scales", (k, rows, cols)
            yield "worldcover/class", (rows, cols)

    def heatmap():
        """A similarity map over a 1,024 x 1,024 px window for one year: the embeddings and scales."""
        rows = cols = slice(size // 2 - 512, size // 2 + 512)
        yield "tessera/embeddings", (years - 1, rows, cols, slice(None))
        yield "tessera/scales", (years - 1, rows, cols)

    def basemap():
        """The app's map background: one year of true colour at every 6th pixel (every chunk of the year)."""
        yield "sentinel2/rgb", (years - 1, slice(None, None, 6), slice(None, None, 6), slice(None))

    return {"evidence_20_hits_5_years": evidence, "heatmap_1024px_one_year": heatmap, "basemap_one_year": basemap}


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return np.array_equal(a, b, equal_nan=np.issubdtype(a.dtype, np.floating))


def timed(layout: str, target: Target, reads, truth=None) -> float:
    root = zarr.open_group(open_store(layout, target), mode="r")
    arrays = {name: root[name] for name in ARRAYS}
    t0 = time.perf_counter()
    got = [(name, sel, arrays[name][sel]) for name, sel in reads()]
    elapsed = round(time.perf_counter() - t0, 3)
    if truth is not None:
        for name, sel, value in got:
            if not same(value, truth[name][sel]):
                raise AssertionError(f"{layout}: {name}{sel} differs from the source")
    return elapsed


def restart_pe(cold: bool) -> None:
    subprocess.run(["bash", ENTERPRISE_SH, "restart-pe"] + (["--cold"] if cold else []), check=True,
                   stdout=subprocess.DEVNULL)


def run(args, target: Target) -> None:
    truth_root = zarr.open_group(source_store(args.truth), mode="r")
    truth = {name: truth_root[name] for name in ARRAYS}
    results = []
    for layout in args.layouts:
        for wname, reads in workloads(truth["tessera/embeddings"].shape).items():
            row = {"layout": layout, "workload": wname}
            if layout.startswith("ent_"):
                restart_pe(cold=True)
                row["cold_s"] = timed(layout, target, reads, truth)
                restart_pe(cold=False)
                row["disk_s"] = timed(layout, target, reads)
                row["memory_s"] = statistics.median(timed(layout, target, reads) for _ in range(args.repeats))
            else:
                timed(layout, target, reads, truth)
                row["direct_s"] = statistics.median(timed(layout, target, reads) for _ in range(args.repeats))
            print(row, flush=True)
            results.append(row)
    save(f"real_region_c{args.concurrency}{args.tag}", {"sizes": sizes(target), "runs": results})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["export", "refs", "sizes", "run"])
    ap.add_argument("source", nargs="?", help="export: the source arrays.lance")
    ap.add_argument("--truth", help="run: the source arrays.lance, to check every first pass against")
    ap.add_argument("--layouts", nargs="*", default=["zarr_ee", "lance_ref_ee", "lance_ee", "ent_ref_ee", "ent_ee"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=64, help="zarr async.concurrency")
    ap.add_argument("--threads", type=int, default=8, help="export: shards written at once")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    zarr.config.set({"async.concurrency": args.concurrency})
    if args.command == "export":
        export(args.source, Target("s3", S3_DIRECT), args.threads)
    elif args.command == "refs":
        t0 = time.perf_counter()
        build_references("lance_ref_ee", Target("s3", S3_DIRECT))
        print(f"lance_ref_ee built in {time.perf_counter() - t0:.1f} s")
    elif args.command == "sizes":
        sizes(Target("s3", S3_DIRECT))
    else:
        run(args, Target("s3", S3_PROXY))


if __name__ == "__main__":
    main()
