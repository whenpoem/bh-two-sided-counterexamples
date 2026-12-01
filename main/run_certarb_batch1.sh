#!/usr/bin/env bash
# Batch 1 of the Arb lower-bound runs: calibration of G and I at coarse steps, then the production runs A, E, H, F, K=124.
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
run() {  # name, then cert_arb arguments
  name="$1"; shift
  echo "=== $name  $(date '+%F %T')" >> certarb_results.log
  "$PY" cert_arb.py "$@" --workers 8 --chunk 8 --log "certarb_${name}.chk" >> certarb_results.log 2>&1
}
run G_cal_lower 237 1 1/20 4.640486 0.231594 1e-4 7 lower
run G_cal_mid   237 1 1/20 4.640486 0.231594 5e-4 7 mid
run I_cal_lower 220 2 1/20 4.563563 0.271154 1e-4 7 lower
run I_cal_mid   220 2 1/20 4.563563 0.271154 5e-4 7 mid
run A 100 1 1/1000 6.24122827558536 0.435368701424218 1e-4 7 lower
run E 150 1 1/100 5.1961 0.3240 1e-4 7 lower
run H 400 1 1/20 4.775866 0.222191 5e-5 7 lower
run F 86 1 1/1000 6.212166948980419 0.43952739322924966 5e-6 7 lower
run K124 124 1 1/100 5.15204 0.328745 5e-6 7 lower
echo "=== batch1 done $(date '+%F %T')" >> certarb_results.log
