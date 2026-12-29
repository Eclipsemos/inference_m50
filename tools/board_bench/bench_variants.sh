#!/usr/bin/env bash
# Run from the board benchmark directory with PY, DET and IMAGES exported.
set -euo pipefail
: "${PY:?}" "${DET:?}" "${IMAGES:?}"
here=$(cd "$(dirname "$0")" && pwd)
server=${SERVER:-./detector}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset M50_PICK M50_ASYNC
for spec in "plain async" "async plain" "plain async"; do
    for mode in $spec; do
        unset M50_ASYNC
        if [[ $mode == async ]]; then export M50_ASYNC=1; fi
        "$PY" "$here/dual_http.py" "$server" "$DET" "$IMAGES" \
            --devices 01 --seconds 20 --rounds 1 --rates 200 --workers 8 --skip-check |
            "$PY" -c 'import json,sys;print(json.dumps(dict(json.load(sys.stdin), mode=sys.argv[1])))' "$mode"
    done
done
