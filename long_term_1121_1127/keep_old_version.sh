#!/bin/bash
# Before the maps and videos are redrawn with a new judgement, keep the current ones:
#   bash keep_old_version.sh 3_weekend_T
# Copies the files that t30-t32 and t36 overwrite in place into old_versions/<name>/ (same names and layout).
set -e
cd "$(dirname "$0")"
name="$1"
[ -n "$name" ] || { echo "usage: bash keep_old_version.sh <folder name, e.g. 3_weekend_T>"; exit 1; }
dest="old_versions/$name"
[ ! -e "$dest" ] || { echo "$dest already exists"; exit 1; }
files="fig_day_links3d_new.png fig_day_links3d_new.pdf fig_heat_how.png fig_heat_how.pdf
       fig_links3d_80min_new.png fig_links3d_80min_new.pdf fig_links3d_new.png fig_links3d_new.pdf
       fig_where_3d.png fig_where_3d.pdf fig_where_bands.png fig_where_bands.pdf fig_where_days.png fig_where_days.pdf fig_where_hours_1121.png fig_where_hours_1121.pdf
       fig_where_hours_1124.png fig_where_hours_1124.pdf fig_where_matrix.png fig_where_matrix.pdf fig_where_nodes.png fig_where_nodes.pdf
       logs/t30_heat.log logs/t31_patterns.log logs/t32_video.log logs/t36_video_numbers.log
       t31_where_numbers.txt t36_video_numbers.txt video/index.html video/still_1124_1038.png video/*.gif video/*.mp4"
for f in $files; do
  mkdir -p "$dest/$(dirname "$f")"
  cp -p "$f" "$dest/$f"
done
echo "kept $(find "$dest" -type f | wc -l) files in $dest"
