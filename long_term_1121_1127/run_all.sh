#!/bin/bash
# Runs the whole analysis of the long-term measurement (RSSI only). Usage:
#   bash run_all.sh            (reads data/2026-11-21_to_2026-11-27_36s_5sheets.xlsx)
#   LONG_XLSX=/path/to/other.xlsx bash run_all.sh
set -e
cd "$(dirname "$0")"
mkdir -p logs
python3 t1_fluctuation.py 2>&1 | tee logs/t1_fluctuation.log
python3 t2_dbscan.py     2>&1 | tee logs/t2_dbscan.log
python3 t3_window_size.py 2>&1 | tee logs/t3_window_size.log
python3 t4_dbscan_table.py 2>&1 | tee logs/t4_dbscan_table.log
python3 t5_paper_dbscan.py 2>&1 | tee logs/t5_paper_dbscan.log        # paper method (delta = 1); the eps = 9.92 runs take most of the time
python3 t6_paper_step.py 2>&1 | tee logs/t6_paper_step.log
python3 t7_cluster_turnover.py 2>&1 | tee logs/t7_cluster_turnover.log
python3 t8_timetable.py 2>&1 | tee logs/t8_timetable.log
python3 t9_reception.py 2>&1 | tee logs/t9_reception.log
python3 t10_presence.py 2>&1 | tee logs/t10_presence.log
python3 t11_breaks.py 2>&1 | tee logs/t11_breaks.log
python3 t12_hmm.py 2>&1 | tee logs/t12_hmm.log                       # needs hmmlearn (pip install hmmlearn)
python3 t13_areas.py 2>&1 | tee logs/t13_areas.log                   # reads t8_nodes.csv
python3 t14_locations.py 2>&1 | tee logs/t14_locations.log              # needs t13_node_layout.csv
python3 t15_rooms.py 2>&1 | tee logs/t15_rooms.log                  # needs t14_locations.py (node positions)
python3 t16_rooms_unsup.py 2>&1 | tee logs/t16_rooms_unsup.log      # needs hmmlearn; uses t15_rooms.py
python3 t17_between.py 2>&1 | tee logs/t17_between.log            # uses t15_rooms.py and the map outlines
python3 t17_explain.py                                              # explanation figures (Japanese labels, IPA font)
python3 t17_explain3d.py                                            # 3-D explanation figures (Japanese labels)
python3 t18_day.py 2>&1 | tee logs/t18_day.log                    # whole day, uses t17_between.py
python3 t18_explain.py 2>&1 | tee logs/t18_explain.log            # explanation figures; needs hmmlearn
python3 t18_raw_table.py 2>&1 | tee logs/t18_raw_table.log        # raw data table (xlsx)
python3 t20_raw_views.py                                            # raw data figures with the same axes (fig_raw_grid, fig_raw_heat_*)
python3 t21_threshold_steps.py 2>&1 | tee logs/t21_threshold_steps.log  # threshold explained step by step (fig_threshold_steps)
python3 t21_threshold_variants.py 2>&1 | tee logs/t21_threshold_variants.log  # threshold from the mean, mean + 2 SD, ... compared
python3 t22_sliding_rooms.py 2>&1 | tee logs/t22_sliding_rooms.log        # classroom judgement with windows moved by one sample
python3 t23_links_periods.py 2>&1 | tee logs/t23_links_periods.log        # threshold judgement for every link
python3 t24_doc_figs.py 2>&1 | tee logs/t24_doc_figs.log            # figures for the new report doc (all windows moved by one sample; after t23)
python3 t25_threshold_steps.py 2>&1 | tee logs/t25_threshold_steps.log  # threshold doc: worked example 8->9 (80-min method)
python3 t26_short_windows.py 2>&1 | tee logs/t26_short_windows.log    # 10-min windows all day, per-link T (99th percentile); writes the judgement cache
python3 t27_timeline_links.py 2>&1 | tee logs/t27_timeline_links.log  # day timeline, links in 3-D per time band
python3 t28_day_fluct.py 2>&1 | tee logs/t28_day_fluct.log            # 11/24 in time order, fluctuation of all 165 links
python3 t29_map.py                                                    # building map from building_layout.csv / building_nodes.csv
python3 t34_judge_db.py 2>&1 | tee logs/t34_judge_db.log              # previous version: 4-step judgement in dB, T from weekend daytime + class-day evenings
python3 t37_judge_weekend.py 2>&1 | tee logs/t37_judge_weekend.log    # current: T from weekend daytime only (+ weekend-night control); writes _cache_t37_day/_night used by t30-t32
python3 t30_heat.py 2>&1 | tee logs/t30_heat.log                      # heat on the map (link paths over 0.6 m cells)
python3 t31_patterns.py 2>&1 | tee logs/t31_patterns.log              # image patterns of where/when (fig_where_*, fig_*links3d_new)
python3 t32_video.py v1 v2 v3 gif 2>&1 | tee logs/t32_video.log       # videos in video/ (needs ffmpeg; takes 10+ minutes)
python3 t33_threshold_explain.py 2>&1 | tee logs/t33_threshold_explain.log  # earlier 5-step threshold figures (fig_th0..th7), kept for comparison
python3 t35_threshold_4steps.py 2>&1 | tee logs/t35_threshold_4steps.log  # previous version: 4-step threshold figures in dB (fig_s0..s6)
python3 t38_threshold_weekend.py 2>&1 | tee logs/t38_threshold_weekend.log  # threshold figures with T from weekend daytime (fig_w0..w6)
python3 t39_control_night.py 2>&1 | tee logs/t39_control_night.log      # evening evidence and weekend-night control (fig_c0..c3)
python3 t40_heat_check.py 2>&1 | tee logs/t40_heat_check.log            # checks of the map-colour numbers (ellipse width, floor height, cells, blue level, paper weights and widths)
python3 t41_worked_example.py 2>&1 | tee logs/t41_worked_example.log    # worked example for the professor: one link, one window, one cell (fig_ex1_sd, fig_ex2_map)
python3 t42_steps34_detail.py 2>&1 | tee logs/t42_steps34_detail.log    # steps 3-4 in detail: ellipse size vs paper widths, cells per floor, numerator/denominator, paper 1/A weights (fig_ex3..5)
python3 t43_cells_concept.py 2>&1 | tee logs/t43_cells_concept.log      # what a cell is: neighbouring cells, link directions, a made-up example (fig_ex6_cells)
python3 t44_video_lines3d.py 2>&1 | tee logs/t44_video_lines3d.log      # 3-D line videos (v4, v5), stills, which pairs can communicate (fig_lines3d_*; needs ffmpeg)
python3 t45_schedule_check.py 2>&1 | tee logs/t45_schedule_check.log    # compare with the real room schedule (fig_sched_rooms, fig_sched_map)
python3 t46_rooms_all.py 2>&1 | tee logs/t46_rooms_all.log            # all 13 booked rooms, per period (fig_sched_rooms_all)
python3 t47_room_links_check.py 2>&1 | tee logs/t47_room_links_check.log  # which links pass over each booked room: ellipse vs straight line (fig_room_links_*F)
python3 t48_unreached3d.py 2>&1 | tee logs/t48_unreached3d.log          # pairs whose radio did not get through, in 3-D (fig_lines3d_unreached)
python3 t49_video_class_lines.py 2>&1 | tee logs/t49_video_class_lines.log  # demo videos: reacting pairs + booked rooms (video/v6_*; needs ffmpeg)
python3 t50_demo_videos.py 2>&1 | tee logs/t50_demo_videos.log            # demo videos, drawing + date + time only (video/demo/; needs ffmpeg)
python3 t36_video_numbers.py 2>&1 | tee logs/t36_video_numbers.log      # numbers quoted about the videos
python3 t19_report_figs.py                                          # Japanese figures for the Overleaf report (fig_r_*)
bash report_overleaf/build_zip.sh                                   # zip for Overleaf (main.tex + figures)
