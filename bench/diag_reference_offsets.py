"""Reference layouts over zarr_sharded compared: table size, open cost, and per-workload requests.

Layouts (lance_zarr.references offsets modes): lance_ref_sharded ("none", one row per object),
lance_ref_chunk_rows ("per_chunk"), lance_ref_shard_rows ("per_shard"); zarr_sharded read directly
as the baseline. A counting proxy (scripts/latency_proxy.py, PROXY_COUNT_FILE) sits in front of
MinIO; pass its URL. "open" is opening the array (key map, blob handles, zarr.json); the workload
rows count only the reads after it.

Usage (from bench/): PROXY_COUNT_FILE=... CONCURRENCY=64 python diag_reference_offsets.py http://127.0.0.1:19002
"""

import os
import sys
import time

import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import S3_DIRECT, Target, open_array, s3_objects, s3_prefix
from workloads import WORKLOADS

COUNTS = os.environ["PROXY_COUNT_FILE"]
LAYOUTS = ["zarr_sharded", "lance_ref_sharded", "lance_ref_chunk_rows", "lance_ref_shard_rows"]
target = Target("s3", sys.argv[1])
zarr.config.set({"async.concurrency": int(os.environ.get("CONCURRENCY", "64"))})


def counts() -> tuple[int, int]:
    time.sleep(0.3)  # let the proxy flush its count file
    try:
        with open(COUNTS) as f:
            r, b = f.read().split()
        return int(r), int(b)
    except (FileNotFoundError, ValueError):
        return 0, 0


def measured(fn, *args, **kwargs):
    r0, b0 = counts()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    dt = time.perf_counter() - t0
    r1, b1 = counts()
    return out, r1 - r0, (b1 - b0) / 1e6, dt


print(f"{'layout':22} {'step':28} {'requests':>8} {'MB':>7} {'seconds':>8}")
for layout in sys.argv[2:] or LAYOUTS:
    if layout.startswith("lance_"):
        import lance

        ds = lance.dataset(target.lance_uri(layout), storage_options=target.lance_opts())
        table_kb = sum(s3_objects(S3_DIRECT, s3_prefix(layout)).values()) / 1e3
        print(f"{layout:22} {'table':28} {ds.count_rows():>8} rows {table_kb:7.1f} KB", flush=True)
    (arr, _), r, mb, dt = measured(open_array, layout, target)
    print(f"{layout:22} {'open':28} {r:8} {mb:7.2f} {dt:8.2f}", flush=True)
    for name, fn in WORKLOADS.items():
        _, r, mb, dt = measured(fn, arr, check=True)
        print(f"{layout:22} {name:28} {r:8} {mb:7.1f} {dt:8.2f}", flush=True)
