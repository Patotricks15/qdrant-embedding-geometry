#!/usr/bin/env bash
# Run against only a newly created local container while holding the supplied lock.
set -euo pipefail
cd "$(dirname "$0")"
: "${LOCK_FILE:?Set LOCK_FILE to the shared research compute lock path}"
PYTHON=${PYTHON:-python3}
OUTPUT=${1:-results-reproduced}

flock -w 7200 "$LOCK_FILE" bash -c '
set -euo pipefail
python=$1
output=$2
cpus=$("$python" -c "import os; print(\",\".join(map(str, sorted(os.sched_getaffinity(0))[:3])))")
name="qdrant-geometry-$$-$RANDOM"
id=$(docker run -d --rm --pull never --name "$name" --cpuset-cpus "$cpus" --cpus=3 --memory=4g \
  -e QDRANT__TELEMETRY_DISABLED=true -e QDRANT__SERVICE__MAX_WORKERS=3 \
  -e QDRANT__STORAGE__PERFORMANCE__MAX_SEARCH_THREADS=3 \
  -e QDRANT__STORAGE__PERFORMANCE__MAX_OPTIMIZATION_THREADS=1 \
  -p 127.0.0.1::6333 qdrant/qdrant:v1.21.0)
trap '\''docker stop "$id" >/dev/null'\'' EXIT
endpoint=$(docker port "$id" 6333/tcp)
for i in $(seq 1 90); do
  if curl -fsS "http://$endpoint/readyz" >/dev/null; then break; fi
  sleep 1
done
curl -fsS "http://$endpoint/readyz" >/dev/null
export QDRANT_URL="http://$endpoint" OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
taskset -c "$cpus" "$python" expanded_study.py --output "$output"
' _ "$PYTHON" "$OUTPUT"
