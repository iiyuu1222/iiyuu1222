#!/bin/bash
# Overleaf 用の zip を作る：図を figures/ にコピーして main.tex と一緒に固める。
# 使い方: bash report_overleaf/build_zip.sh [出力先.zip]
set -e
cd "$(dirname "$0")"
OUT="${1:-overleaf_report.zip}"
mkdir -p figures
for f in fig_3d_setup fig_raw_grid fig_explain_sd fig_r_activity fig_explain_shift fig_r_presence \
         fig_3d_class fig_3d_break fig_explain_threshold fig_r_rooms fig_explain_hmm fig_3d_idea \
         fig_explain_5274 fig_3d_day fig_day_where fig_r_dbscan fig_raw_heat_2F fig_raw_heat_3F fig_raw_heat_4F fig_threshold_steps fig_threshold_ruler fig_sliding_rooms fig_links_count fig_links_3d_1124 fig_links_periods_max; do
  cp "../$f.png" figures/
done
rm -f "$OUT"
zip -q -r "$OUT" main.tex figures
echo "wrote $OUT"
