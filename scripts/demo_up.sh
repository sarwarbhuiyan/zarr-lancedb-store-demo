#!/usr/bin/env bash
# Bring the Enterprise demo back up without losing data. Safe to re-run.
#   1. Docker Desktop
#   2. the existing MinIO and toxiproxy containers, restarted rather than recreated: MinIO has no
#      volume, so recreating it (what s3_up.sh does) empties the bench bucket
#   3. the toxiproxy latency proxy on :19001, which toxiproxy keeps in memory only
#   4. the query node and plan executor (scripts/enterprise.sh start), then a smoke check
# Falls back to s3_up.sh only when the MinIO container is gone; the bucket is then empty and the
# tables need rebuilding before the demo can read them. A missing toxiproxy is recreated on its own.
set -euo pipefail
cd "$(dirname "$0")/.."
LATENCY_MS="${LATENCY_MS:-20}"
JITTER_MS="${JITTER_MS:-5}"
TOXIPROXY=localhost:18474

if ! docker info >/dev/null 2>&1; then
  open -a Docker
  for _ in $(seq 1 90); do docker info >/dev/null 2>&1 && break; sleep 2; done
  docker info >/dev/null 2>&1 || { echo "Docker daemon did not come up" >&2; exit 1; }
fi

if docker container inspect zlbench-minio >/dev/null 2>&1; then
  docker container inspect zlbench-toxiproxy >/dev/null 2>&1 ||
    docker create --name zlbench-toxiproxy --network zlbench -p 18474:8474 -p 19001:19001 \
      ghcr.io/shopify/toxiproxy:2.9.0 >/dev/null
  docker start zlbench-minio zlbench-toxiproxy >/dev/null
else
  echo "zlbench-minio missing: creating it with an EMPTY bench bucket" >&2
  scripts/s3_up.sh
fi
for _ in $(seq 1 30); do
  curl -sf localhost:19000/minio/health/live >/dev/null && curl -sf "$TOXIPROXY/version" >/dev/null && break
  sleep 1
done

curl -sf "$TOXIPROXY/proxies/s3" >/dev/null ||
  curl -sf -X POST "$TOXIPROXY/proxies" \
    -d '{"name":"s3","listen":"0.0.0.0:19001","upstream":"zlbench-minio:9000","enabled":true}' >/dev/null
curl -sf "$TOXIPROXY/proxies/s3/toxics/latency" >/dev/null ||
  curl -sf -X POST "$TOXIPROXY/proxies/s3/toxics" \
    -d "{\"name\":\"latency\",\"type\":\"latency\",\"stream\":\"downstream\",\"attributes\":{\"latency\":${LATENCY_MS},\"jitter\":${JITTER_MS}}}" >/dev/null
echo "minio :19000 (direct), toxiproxy :19001 ($(curl -sf "$TOXIPROXY/proxies/s3/toxics/latency" |
  uv run python -c 'import json,sys; a=json.load(sys.stdin)["attributes"]; print(f"+{a["latency"]}ms ±{a["jitter"]}ms")'))"

uv run python - <<'PY'
import boto3

s3 = boto3.client("s3", endpoint_url="http://localhost:19000", aws_access_key_id="minioadmin",
                  aws_secret_access_key="minioadmin", region_name="us-east-1")
prefixes = s3.list_objects_v2(Bucket="bench", Prefix="zarr/", Delimiter="/").get("CommonPrefixes", [])
tables = [p["Prefix"][len("zarr/"):-1] for p in prefixes]
print(f"s3://bench/zarr/: {len(tables)} tables {tables}")
if not tables:
    raise SystemExit("bench bucket has no zarr/ tables: rebuild them before starting Enterprise")
PY

scripts/enterprise.sh start
scripts/enterprise.sh status

uv run python - <<'PY'
import lancedb

db = lancedb.connect("db://zarr", host_override="http://127.0.0.1:47410", api_key="localkey", region="us-east-1")
for name in db.list_tables().tables:
    print(f"  {name}: {db.open_table(name).count_rows():,} rows")
PY
