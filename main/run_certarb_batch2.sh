#!/usr/bin/env bash
# Batch 2: G (K=237, q=0.05) and I (K=220, two alternatives) with per-segment steps from plan_deltas.py.
# Starts after batch 1 has finished.
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
until grep -q "batch1 done" certarb_results.log; do sleep 60; done
run() {
  name="$1"; shift
  echo "=== $name  $(date '+%F %T')" >> certarb_results.log
  "$PY" cert_arb.py "$@" --workers 8 --chunk 8 --log "certarb_${name}.chk" >> certarb_results.log 2>&1
}
run G 237 1 1/20 4.640486 0.231594 1e-4 7 lower --deltas deltas_G.json
run I 220 2 1/20 4.563563 0.271154 1e-4 7 lower --deltas deltas_I.json
echo "=== batch2 done $(date '+%F %T')" >> certarb_results.log
