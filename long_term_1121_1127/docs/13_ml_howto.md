# 機械学習の実行方法（授業あり／なしの 0/1、3 週間）

フォルダ `long_term_1121_1127/` の中で実行する。結果の数値は REPORT.md の 7-44〜7-60、まとめは `docs/11_ml_summary.pdf`・`docs/12_ml_brief.pdf`。
この文書の PDF は `pandoc 13_ml_howto.md -o 13_ml_howto.pdf --pdf-engine=lualatex -V documentclass=ltjsarticle -V geometry:margin=16mm -V fontsize=10pt` で作る（docs の中で）。

## 1. 準備

| 必要なもの | 内容 |
|---|---|
| Python | 3.13（3.11 以上なら動くはず） |
| パッケージ | numpy 2.5、pandas 3.0、matplotlib 3.11、scikit-learn 1.9、xgboost 3.4、lightgbm 4.7、openpyxl（xlsx を読む）、torch 2.15（ディープラーニングだけ。CPU で動く） |
| 日本語フォント | IPA フォント（図の文字。Ubuntu なら `fonts-ipafont`） |
| PDF を作るとき | LuaLaTeX（`docs/*.tex`） |

```bash
pip install numpy pandas matplotlib scikit-learn xgboost lightgbm openpyxl torch
```

**データ**（リポジトリに入っている）

| ファイル | 中身 |
|---|---|
| `data/2026-11-21_to_2026-11-27_36s_5sheets.xlsx` ほか 2 つ | 3 週間の測定（使うのは RSSI のシートだけ） |
| `t45_room_schedule.csv`・`t52_room_schedule_w2.csv`・`t61_room_schedule_w3.csv` | 3 週間の部屋の予約（正解） |
| `building_nodes.csv` | ノードの階と地図の位置 |

xlsx は最初の実行で読み、`_cache_rssi*.pkl` に保存する（2 回目からは速い）。揺れと閾値の計算は `_cache_three_weeks_judge.npz` に保存される。作り直すときはこのファイルを消す。

## 2. 処理の流れ

```
xlsx（36 秒ごとの RSSI）
  → three_weeks.py   3 週間をつなぐ、10 分の窓の揺れ（標準偏差）、リンクごとの閾値 T、使える 148 本を選ぶ
  → 入力を作る       t81_no_future.py の features()（同じ日の未来を使わない 3 つの値、444 個）
                     （t70_room_all_links.py の period_features() は後の休み時間も使う古い形）
  → 正解を作る       t70_room_all_links.py の labels()（予約から 1／0、ほかの予約は除く）
  → 学習とテスト     2 週で学習 → 残り 1 週（3 通り）、1 週で学習（2 通り）。t70 の SCHEMES
  → モデル           t77_room01_models.py の tab_prob()（表のモデル）・deep_probs()（ディープラーニング）
  → 採点             正解率、同じ時限どうしの AUC（t70 の within()）、電波なし（t72 の share()）
```

## 3. スクリプトと実行コマンド

時間は 4 コアの CPU での目安。結果は `*_numbers.txt`（数値）、`*.csv`（表）、`fig_*.png/.pdf`（図）に出る。

| 何をするか | コマンド | 時間 | REPORT |
|---|---|---|---|
| 0/1 の判定の基本（電波なし・電波・前の週の予約表） | `python3 t72_room_01.py` | 5 分 | 7-44 |
| 時限の途中で判定（10〜100 分の時点まで） | `python3 t73_room_realtime.py` | 5 分 | 7-45 |
| 9 つのモデル（ディープラーニングを含む） | `python3 t77_room01_models.py` | 30 分 | 7-49 |
| 生データだけで学習 | `python3 t80_raw_only.py` | 10 分 | 7-52 |
| 同じ日の未来を使わない形・閾値の作り方 | `python3 t81_no_future.py` | 10 分 | 7-53 |
| 生データの欠損の扱い 3 通り | `python3 t82_raw_missing.py` | 2〜3 時間 | 7-54 |
| 逆問題 | `python3 t83_inverse.py` | 2 分 | 7-55 |
| 生データと加工したデータを並べる（t82 のあと） | `python3 t86_raw_vs_processed.py` | 25 分 | 7-58 |
| 3 つの値は全部いるか | `python3 t87_feature_ablation.py` | 15 分 | 7-59 |
| 揺れの窓の長さ | `python3 t88_sd_window.py` | 25 分 | 7-60 |
| 部屋ごと・立体の効果・その部屋自身を読んでいるか | `python3 t74_floors.py`、`t75_room_specific.py`、`t76_flow_or_timetable.py` | 各 5 分 | 7-46〜7-48 |
| ほかに当てられるもの | `python3 t78_other_targets.py` | 3 分 | 7-50 |

- 図だけ描き直すとき：`python3 t77_room01_models.py --figure` のように `--figure` を付ける（t72・t73・t77・t80〜t83・t86〜t88）。
- 順番の決まり：t86 は t82 の結果を、t84 は t83 の結果を読むので、あとで実行する。
- まとめて実行：`bash run_ml.sh`（t82 を除く。t82 も入れるときは `bash run_ml.sh all`）。ログは `logs/`。

## 4. 変えたいときに直す場所

| 変えたいもの | 場所 |
|---|---|
| 学習とテストの組 | `t70_room_all_links.py` の `SCHEMES` |
| 部屋（12 部屋、ノードのある 3 部屋） | `t70_room_all_links.py` の `ROOMS`・`NODE_ROOMS` |
| 揺れの窓の長さ（17 サンプル）・窓に必要な受信（5）・閾値（上位 1 %） | `two_weeks.py` の `L`、`three_weeks.py` の `MIN_VALID`・`Q`（変えたら `_cache_three_weeks_judge.npz` を消して作り直す） |
| 入力の 3 つの値 | `t81_no_future.py` の `features()` |
| モデルの設定 | `t77_room01_models.py` の `tab_prob()`・`deep_probs()` |
| 時限と休み時間 | `two_weeks.py` の `PERIODS`、`t70_room_all_links.py` の `GAPS` |
