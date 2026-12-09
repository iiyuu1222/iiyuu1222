#!/bin/bash
# Runs the whole analysis of the long-term measurement (RSSI only). Usage:
#   LONG_XLSX=/path/to/2026-11-21_to_2026-11-27_36s_5sheets.xlsx bash run_all.sh
set -e
cd "$(dirname "$0")"
mkdir -p logs
python3 t1_fluctuation.py 2>&1 | tee logs/t1_fluctuation.log
python3 t2_dbscan.py     2>&1 | tee logs/t2_dbscan.log
python3 t3_window_size.py 2>&1 | tee logs/t3_window_size.log
python3 t4_dbscan_table.py 2>&1 | tee logs/t4_dbscan_table.log
