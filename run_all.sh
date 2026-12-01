#!/bin/bash
PY="${PYTHON:-python}"
export PYTHONUTF8=1
for p in canary p1 p2 p3 p2r2; do
  "$PY" search.py --plan $p --procs 20 >> results/search_$p.log 2>&1
done
echo ALLDONE >> results/search_done.log
