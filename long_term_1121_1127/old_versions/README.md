# 古い版（地図の図と動画）

地図の図と動画は、判定のしかたを変えるたびに、同じファイル名で描き直している。
描き直す前のものを、版ごとにこのフォルダに残す。今の版は 1 つ上のフォルダ（`long_term_1121_1127/`）にある。

| フォルダ | 版 | T（閾値）をつくった時間 | 文書の書き出し | Claude の上の文書・動画ページ |
| --- | --- | --- | --- | --- |
| `1_5steps/` | 5 つの手順（揺れを土日の昼の揺れで割ってから T と比べる、`t26`） | 土日の昼 9:00〜18:40 ＋ 授業日の夜 19:00〜20:30 | [docs/03_map_threshold_5steps.md](../docs/03_map_threshold_5steps.md) | 文書 https://claude.ai/artifact/UTypoxZaxV8Q2LDTn4NfCs ・動画 https://claude.ai/artifact/X5uoyQY6JVCPfQQSJFYSgh |
| `2_4steps/` | 4 つの手順（揺れを dB のまま T と比べる、`t34`） | 土日の昼 9:00〜18:40 ＋ 授業日の夜 19:00〜20:30 | [docs/04_map_threshold_4steps.md](../docs/04_map_threshold_4steps.md) | 文書 https://claude.ai/artifact/6YanEBB6ELXeuAZ6kFXGZk ・動画 https://claude.ai/artifact/UwsQRhwW4YabDGdhUWDmbZ |
| （今の版。1 つ上のフォルダ） | 4 つの手順（`t37`） | 土日の昼 9:00〜18:40 だけ | [docs/05_map_threshold_weekend.md](../docs/05_map_threshold_weekend.md) | 文書 https://claude.ai/artifact/BkCTCF9DpGgbP9eu1vq5r1 ・動画 https://claude.ai/artifact/5hX5cnQqJtLnC3UQ6Ebxec |

## 中身

- 地図の図（`fig_where_*`・`fig_links3d_new`・`fig_day_links3d_new` など）、動画と GIF（`video/`）、その数字（`t31_where_numbers.txt`・`t36_video_numbers.txt`）、走らせたときの記録（`logs/`、`2_4steps/` だけ）。
- ファイル名と置き場所は今の版と同じ。今の版と中身が同じファイルは入れていない。
- `video/index.html` を同じフォルダの mp4 と一緒にダウンロードしてブラウザで開くと、その版の動画のページが見られる。
- `1_5steps/` と `2_4steps/` は、判定が窓の 99.998 % で同じ（REPORT.md の 7-14）。そのため 2 つの図はほとんど同じに見える。
- 古い文書（`docs/02`〜`04`）に貼った当時の図は、`docs/img_before_4steps/` と `docs/img_before_weekend_T/` にある。
- 地図より前の版の図（`fig_short_*`・`fig_doc_*` など）は名前が別なので、1 つ上のフォルダにそのまま残っている。

## その版のファイルを全部見るとき（スクリプトも）

今の `t30`〜`t32`・`t36` は今の判定（`t37`）を読むので、古い版の図を描き直すには、そのときのスクリプトを使う。GitHub でそのときのコミットを開くと、全部のファイルがその時の中身で見られる。

- `1_5steps/`：https://github.com/iiyuu1222/iiyuu1222/tree/64403e29963ed14ca605aa3ccb451dcf2d2d6f87/long_term_1121_1127
  （青い色をつける前の、いちばん最初の地図と動画は https://github.com/iiyuu1222/iiyuu1222/tree/ec28ab7df5282a04922b7af1f84142fec723a0ec/long_term_1121_1127 ）
- `2_4steps/`：https://github.com/iiyuu1222/iiyuu1222/tree/ab60ed341a06f4c0c865a96033f9f421a4f08aac/long_term_1121_1127
- 今の版を最初に入れたとき：https://github.com/iiyuu1222/iiyuu1222/tree/c4e5c15d71931d081feb4b8d75e34b48ee538098/long_term_1121_1127

## 地図の形を直す前（`layout_before_wc_ev/`）

2026-12-14 に `building_layout.csv` のトイレと EV を直した（中央と東の EV はトイレに囲まれた真ん中にある。東の北側の、それまでトイレとして描いていた部屋は研究室）。直す前の `building_layout.csv` と、それで描いた `fig_map_plan`・`fig_map_3d` を `layout_before_wc_ev/` に残してある。くわしくは REPORT.md の 7-21。

## 西の棟と 4 階の吹き抜けを消す前（`layout_with_west_wing/`）

2026-12-14 に、ノードのない西の棟（西のホールより西）と、4 階の 5374 の真上の吹き抜けを地図から消した。消す前（トイレと EV を直したあと）の `building_layout.csv` と `fig_map_plan`・`fig_map_3d` を `layout_with_west_wing/` に残してある。

## 部屋を分ける前・題と凡例があったとき（`map_before_room_split/`）

2026-12-14 に、中央の廊下の南の部屋（5261・5262 など）を 2 つに分け、地図の図から題・説明・凡例を外し、「○ 階」の字を大きくした。その前の `building_layout.csv` と `fig_map_plan`・`fig_map_3d`（題と凡例つき）を `map_before_room_split/` に残してある。

## 線の動画を今の地図で描き直す前（`lines_old_map/`）

2026-12-14 に、線の動画（`v4_lines_1124.mp4`・`v5_lines_week.mp4`、静止画 `still_lines_1124_1038.png`）と図（`fig_lines3d_moments`・`fig_lines3d_comm`）を、今の地図（トイレと EV を直し、西の棟と 4 階の吹き抜けを消したもの）で描き直した。前の地図で描いたものと数値・記録を `lines_old_map/` に残してある。

## ヒートマップを今の地図で描き直す前（`3_weekend_T_old_map/`）

2026-12-14 に、ヒートマップ（`fig_where_*`・`fig_heat_how` など）と、その動画 v1〜v3・GIF・静止画、t39 の図（`fig_c0`〜`c3`）と数値を、今の地図で描き直した。判定は同じ（T は土日の昼）で、前の地図で描いたものを `3_weekend_T_old_map/` に残してある。くわしくは REPORT.md の 7-27。

## 次に描き直すとき

先に今の図と動画をここへ写してから、新しい判定で走らせる。

```bash
bash keep_old_version.sh 3_weekend_T
```
- `room_nodes_used_only/`：部屋ごとに使っているノードの図（t62、2026-12-16）の最初の版。使った組だけを描いていた。今の版は被っている組をすべて描き、使ったものを色で分ける。
- `two_weeks_analysis/`：2 週間（11/21〜12/4）で作った検証（t54〜t59、文書 `docs/09_two_weeks_analysis`）、13 部屋の図（t53、第 1・2 週）、部屋ごとのノードの図（t62）の図・数値・スクリプト（2026-12-16）。今は 3 週間（11/21〜12/11、`three_weeks.py`）で作り直している。
