#!/bin/bash
PY="${PYTHON:-python}"
export PYTHONUTF8=1
for p in p1 canary p2 p3 p2r2; do
  "$PY" search.py --plan $p --procs 20 >> results/search2_$p.log 2>&1
done
echo ALLDONE >> results/search2_done.log
