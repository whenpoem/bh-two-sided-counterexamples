#!/usr/bin/env bash
# Batch 3: counterexamples B, C (coarse step is enough) and calibration of D (K=44, q about 1.5e-133).
# Runs with 3 workers alongside batch 2.
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
run() {
  name="$1"; shift
  echo "=== $name  $(date '+%F %T')" >> certarb_results3.log
  "$PY" cert_arb.py "$@" --workers 3 --chunk 8 --log "certarb_${name}.chk" >> certarb_results3.log 2>&1
}
run B_mid   100 2 1.0679e-4 7.310522019665308 0.5391889564524895 1e-3 8 mid
run B       100 2 1.0679e-4 7.310522019665308 0.5391889564524895 1e-4 8 lower
run C_mid   60 1 3.7004e-12 13.5 0.7929783151673631 1e-3 9.5 mid
run C       60 1 3.7004e-12 13.5 0.7929783151673631 1e-4 9.5 lower
run D_cal_mid   44 1 1.5084e-133 48.92553491439938 0.9772385088179252 1e-4 27 mid --split 0.25
run D_cal_lower 44 1 1.5084e-133 48.92553491439938 0.9772385088179252 1e-4 27 lower --split 0.25
echo "=== batch3 done $(date '+%F %T')" >> certarb_results3.log
