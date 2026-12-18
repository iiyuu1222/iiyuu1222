#!/usr/bin/env bash
# Run the machine-learning scripts of the 0/1 room answer in order (see docs/13_ml_howto.md).
# Usage: bash run_ml.sh        (all but t82, about 3 hours on 4 cores)
#        bash run_ml.sh all    (also t82, the raw-data missing-value comparison, 2-3 hours more)
set -e
cd "$(dirname "$0")"
mkdir -p logs
run() {
  echo "== $1 ($(date +%H:%M))"
  python3 "$1" > "logs/${1%.py}.log" 2>&1
}
run t72_room_01.py
run t73_room_realtime.py
run t74_floors.py
run t75_room_specific.py
run t76_flow_or_timetable.py
run t77_room01_models.py
run t78_other_targets.py
run t80_raw_only.py
run t81_no_future.py
if [ "$1" = "all" ]; then
  run t82_raw_missing.py
fi
run t83_inverse.py
run t84_week_shift_detail.py
if [ -f t82_raw_missing.csv ]; then
  run t86_raw_vs_processed.py
else
  echo "t86 skipped: run with 'all' first (it needs t82_raw_missing.csv)"
fi
run t87_feature_ablation.py
run t88_sd_window.py
echo "== done ($(date +%H:%M))"
