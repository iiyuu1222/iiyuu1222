# 5号館 長期 RSSI 測定（2026-11-21 土 〜 11-27 金）

5号館の 2〜4 階に LoRa ノードを 18 台置き、ノード同士の電波の強さ（RSSI）を 36 秒ごとに 1 週間記録したデータの解析。
使うのは RSSI のシートだけ（温度・湿度などの環境のシートは使わない）。

## まず見るもの

| 何を見たいか | ファイル |
| --- | --- |
| **手順 3・4 の詳しい説明**：マスとは何か（図つき）、リンクが通るマス（だ円・階をまたぐだ円体）とマスの値（分子と分母、逆投影）の式の意味、実際の数字、論文のどの式・どの節にあたるか、参考文献 6 つ | [docs/08_steps34_detail.md](docs/08_steps34_detail.md)（[PDF](docs/08_steps34_detail.pdf)） |
| **先生への報告用：地図の色の決め方**：マスとは何か（短い説明）、4 つの手順の式・その式を使う理由・実際の数字での計算例（11/24 10:38、リンク 11→13、教室 5351 の 1 マスが 9／15＝60 % になるまで） | [docs/07_heat_worked_example.md](docs/07_heat_worked_example.md)（[PDF](docs/07_heat_worked_example.pdf)） |
| **地図の色（ヒートマップ）のつくり方の根拠**：使った式と参考文献、論文と数字が違う理由、データでの確かめ | [docs/06_heat_rationale.md](docs/06_heat_rationale.md)（[PDF](docs/06_heat_rationale.pdf)） |
| **いちばん新しいまとめ**：T（閾値）を土日の昼だけでつくった判定と、地図・動画・対照実験（T を土日の夜でつくった場合） | [docs/05_map_threshold_weekend.md](docs/05_map_threshold_weekend.md)（[PDF](docs/05_map_threshold_weekend.pdf)） |
| 前の版（4 つの手順。T に授業日の夜 19:00〜20:30 も使った版） | [docs/04_map_threshold_4steps.md](docs/04_map_threshold_4steps.md)（[PDF](docs/04_map_threshold_4steps.pdf)） |
| その前の版（5 つの手順、「いつもの揺れで割る」手順あり） | [docs/03_map_threshold_5steps.md](docs/03_map_threshold_5steps.md)（[PDF](docs/03_map_threshold_5steps.pdf)） |
| 最初の閾値判定（80 分の区間と、10 分の窓の 2 通りを試した版） | [docs/02_threshold_first.md](docs/02_threshold_first.md)（[PDF](docs/02_threshold_first.pdf)） |
| 全体のレポート（生データ、揺らぎ、学習、HMM、DBSCAN、閾値） | [docs/01_report.md](docs/01_report.md)（[PDF](docs/01_report.pdf)） |
| 動画（11/24 の 1 日、11/21 と 11/24 の比較、1 週間） | [video/](video/)（`v1_1124.mp4`・`v2_1121_1124.mp4`・`v3_week.mp4`。`index.html` をブラウザで開くと説明つきで見られる） |
| **線の動画（立体）**：反応したノードの組を、2 台を結ぶ線が太く濃くなる形で描いた動画。2〜4 階をななめ上から見て、同じ場所の上下の階のノードは縦に並ぶ（11/24 の 1 日と 1 週間） | [video/v4_lines_1124.mp4](video/v4_lines_1124.mp4)・[video/v5_lines_week.mp4](video/v5_lines_week.mp4)、静止画 [video/still_lines_1124_1038.png](video/still_lines_1124_1038.png)・[fig_lines3d_moments.png](fig_lines3d_moments.png)（11/24 の 6 つの時刻） |
| **通信できる組・できない組**：18 台の 2 台の組 153 組を、① 使った 91 組、② 受信が少ない 28 組、③ 1 回も受信がない 34 組に分けて、同じ立体の図に描いた | [fig_lines3d_comm.png](fig_lines3d_comm.png)（組の一覧 `t44_pairs_comm.csv`）、届かなかった組だけを今の地図に描いた [fig_lines3d_unreached.png](fig_lines3d_unreached.png)・届いた組だけ [fig_lines3d_reached.png](fig_lines3d_reached.png) |
| **本当の教室の予定と比べる**：施設予約の画面から写した 11/21〜27 の予定（13 部屋）と「反応あり」。5251 はよく合い、北側の教室は地図で見えない。土曜の昼に部活と授業が入っていた | [fig_sched_rooms.png](fig_sched_rooms.png)・[fig_sched_map.png](fig_sched_map.png)・13 部屋すべて [fig_sched_rooms_all.png](fig_sched_rooms_all.png)、上を通るリンクの確かめ [2F](fig_room_links_2F.png)・[3F](fig_room_links_3F.png)・[4F](fig_room_links_4F.png)、予定 `t45_room_schedule.csv`、REPORT.md の 7-22 |
| **2 週間で 13 部屋の時限ごとの図**：T は両方の土日の昼から。週ごとに 1 枚。実線の枠＝授業、点線＝授業以外の予約 | [第 1 週](fig_sched_rooms_all_w1.png)・[第 2 週](fig_sched_rooms_all_w2.png)、REPORT.md の 7-31 |
| **部屋ごとに使っているノード**（12 部屋、週ごとのリンク） | [fig_room_nodes.png](fig_room_nodes.png)・立体 [fig_room_nodes3d.png](fig_room_nodes3d.png)、一覧 `t62_room_nodes.csv`、REPORT.md の 7-35 |
| **5 つのモデルでくらべる**（決定木・ランダムフォレスト・XGBoost・LightGBM・SVM） | [fig_five_models.png](fig_five_models.png)、REPORT.md の 7-42 |
| **2 週で学習・次元削減**（平日の時限を当てる） | [fig_identify_dimred.png](fig_identify_dimred.png)、REPORT.md の 7-40 |
| **平日の時限を当てる：特徴のくらべ**（ノードごとの SD/T が良い。予約が完全に分かった場合の上限も） | [fig_identify_periods.png](fig_identify_periods.png)、REPORT.md の 7-39 |
| **第 1 週で学習して第 2・3 週を特定する**（何曜日の何限か、土日か平日か） | [fig_identify_weeks.png](fig_identify_weeks.png)、REPORT.md の 7-38 |
| **週をまたぐ学習とクラスタ**（第 1 週で学習して第 2・3 週でテスト、同じクラスタに入るか） | [fig_ml_weeks.png](fig_ml_weeks.png)・[fig_cluster_weeks.png](fig_cluster_weeks.png)、REPORT.md の 7-37 |
| **3 週間の測定値による検証**（2 週間版に第 3 週を加えて作り直した。方針→生の値→標準偏差→リンクごと→週をずらす→リンク間の相関→部屋の利用） | [docs/10_three_weeks_analysis.pdf](docs/10_three_weeks_analysis.pdf)、図 `fig_raw3w_*`・`fig_sd_check`・`fig_link_focus`・`fig_week_shift`・`fig_link_corr`・`fig_room_use`、13 部屋の図 `fig_sched_rooms_all_w1`〜`_w3`、REPORT.md の 7-36 |
| **機械学習の結果のまとめ**（授業あり／なしの 0/1、9 つのモデルとディープラーニング、生データだけ、同じ日の未来を使わない形、逆問題、部屋ごと・ノードの置き方、ほかに当てられるもの） | [docs/11_ml_summary.pdf](docs/11_ml_summary.pdf)、REPORT.md の 7-38〜7-57 |
| **先生への報告用：機械学習の結果**（4 ページ。目的・方法・生データと加工したデータ・3 つの値は必要か・逆問題・わかったこと・課題） | [docs/12_ml_brief.pdf](docs/12_ml_brief.pdf)、REPORT.md の 7-53〜7-59 |
| **機械学習の実行方法**（準備、処理の流れ、スクリプトごとのコマンドと時間、変えたいときに直す場所。まとめて実行は `bash run_ml.sh`） | [docs/13_ml_howto.md](docs/13_ml_howto.md)（[PDF](docs/13_ml_howto.pdf)） |
| **機械学習のまとめ（これだけ見ればよい版）**（先生への説明用。データの作り方〔正解ラベル・生データ・加工した入力・閾値 T・計算例〕、欠損値の扱い〔これまでの全パターン〕、結果〔9 モデル・生データと加工・3 つの値・窓の長さ・未来と閾値・逆問題ほか〕。データと結果の表は `ml_data/` の Excel と CSV） | [docs/14_ml_data.pdf](docs/14_ml_data.pdf)、[ml_data/ml_dataset.xlsx](ml_data/ml_dataset.xlsx)、[ml_data/ml_raw_input.xlsx](ml_data/ml_raw_input.xlsx) |
| **2 週間の測定値による検証**（方針に沿って：生の値→標準偏差は適切か→リンクごと→1 週間ずらし→リンク間の相関→部屋の利用） | [docs/09_two_weeks_analysis.pdf](docs/09_two_weeks_analysis.pdf)、図 `fig_raw2w_*`・`fig_sd_check`・`fig_link_focus`・`fig_week_shift`・`fig_link_corr`・`fig_room_use`、REPORT.md の 7-32 |
| **デモ用の動画（今の地図）**：反応した組だけ赤い線、授業・予約が入っている部屋を黄色にした動画（11/24 の 1 日と 1 週間）。線の動画（v4・v5）も今の地図で描き直した | [video/v6_class_lines_1124.mp4](video/v6_class_lines_1124.mp4)・[video/v6_class_lines_week.mp4](video/v6_class_lines_week.mp4)、REPORT.md の 7-26 |
| **デモ用の動画（図と日付と時刻だけ）**：線、反応した組＋授業・予約の部屋、ななめから見たヒートマップ。それぞれ 11/24 の 1 日と 1 週間 | [video/demo/](video/demo/)（`lines_*`・`class_lines_*`・`heat3d_*`）、REPORT.md の 7-28 |
| 古い版の地図・動画（描き直す前のもの） | [old_versions/](old_versions/)（版ごとのフォルダと説明） |
| 全部の数字・手順の記録（技術的なメモ） | [REPORT.md](REPORT.md) |
| 先生向けの報告書（LaTeX） | [report_overleaf/](report_overleaf/)（`main.tex` と `figures/`、組んだ結果は `main_preview.pdf`） |

`docs/` の 8 つは Claude Docs の文書を 2026-12-13（07 と 08 は 2026-12-14）に書き出したもの。図はこのフォルダの画像ファイルにつないである。
07 と 08 は 2026-12-14 に「マスとは何か」を書き足して書き出し直した。その前の書き出し（07 の版 17、08 の版 16）は `docs/old_exports/` に残してある。
前の版の文書に貼った当時の画像で、そのあと描き直したものは `docs/img_before_4steps/`（4 つの手順にしたとき）と `docs/img_before_weekend_T/`（T を土日の昼だけにしたとき）に残してある。

Claude の上の元の文書・ページ（ログインが必要）：

- 手順 3・4 の詳しい説明（だ円と逆投影の式、参考文献）：https://claude.ai/artifact/HHugNRpRERhXqhxAsDuutf
- 地図の色の決め方（先生への報告用、式・理由・計算例）：https://claude.ai/artifact/DPBm8j4KoG6SBfjpTzyESy
- 地図の色（ヒートマップ）のつくり方の根拠（使った式と参考文献）：https://claude.ai/artifact/MQTNQRzbjiZhTNhLNpeebm
- T を土日の昼だけでつくった判定（最新）：https://claude.ai/artifact/BkCTCF9DpGgbP9eu1vq5r1
- 動画のページ（最新、T を土日の昼だけでつくった判定）：https://claude.ai/artifact/5hX5cnQqJtLnC3UQ6Ebxec
- 4 つの手順による閾値判定（前の版、T に授業日の夜も使った）：https://claude.ai/artifact/6YanEBB6ELXeuAZ6kFXGZk
- 動画のページ（前の版、4 つの手順）：https://claude.ai/artifact/UwsQRhwW4YabDGdhUWDmbZ
- 閾値判定のていねいな説明（前の版、5 つの手順）：https://claude.ai/artifact/UTypoxZaxV8Q2LDTn4NfCs
- 閾値による判定の方法と結果（最初の版）：https://claude.ai/artifact/XwwRJs6c74E7eok2zqYT2a
- 全体のレポート：https://claude.ai/artifact/B5gdFadwH2qU689rcKomXN
- 動画のページ（5 つの手順の版）：https://claude.ai/artifact/X5uoyQY6JVCPfQQSJFYSgh

## フォルダの中身

| 場所 | 中身 |
| --- | --- |
| `data/2026-11-21_to_2026-11-27_36s_5sheets.xlsx` | 元のデータ（36 秒ごと 16,800 行。RSSI・Temperature・Humidity・Pressure・TVOC の 5 シート） |
| `data/2026-11-28_to_2026-12-04_36s_5sheets.xlsx` | 次の 1 週間（11/28〜12/4）の元のデータ（同じ形）。最初の確かめは `t51_week2_overview.py`・`t51_week2_numbers.txt`（REPORT.md の 7-29）。この週の教室の予定は `t52_room_schedule_w2.csv`（土日も一日中予約が入っていた。7-30） |
| `data/2026-12-05_to_2026-12-11_36s_5sheets.xlsx` | 3 週目（12/5〜12/11）の元のデータ（同じ形）。最初の確かめは `t60_week3_overview.py`・`t60_week3_numbers.txt`（REPORT.md の 7-33）。この週の教室の予定は `t61_room_schedule_w3.csv`、その後の日は `t61_room_schedule_later.csv`（7-34） |
| `_cache_rssi.pkl` | RSSI シートを読んだ結果のキャッシュ（Excel を読むのは遅いので） |
| `_cache_t26_judgement.npz` | 前の版（5 つの手順）の窓ごとの判定 |
| `_cache_t34_judgement.npz` | 前の版（4 つの手順、T に授業日の夜も使った）の窓ごとの判定 |
| `_cache_t37_day.npz` | 最新（T を土日の昼だけでつくった）の窓ごとの判定。地図・動画はこれを使う |
| `_cache_t37_night.npz` | 対照実験（T を土日の夜だけでつくった）の窓ごとの判定 |
| `_cache_t30_weights.npz` | 地図の色を作るときの、マスとリンクの重み |
| `t18_raw_rssi.xlsx` | RSSI を見やすく並べ直した表 |
| `t1_*.py` 〜 `t105_*.py` | 解析のスクリプト（番号の順に作った。何をするかは各ファイルの最初と REPORT.md の表） |
| `t*_numbers.txt`・`t*.csv` | スクリプトが出した数字 |
| `fig_*.png`・`fig_*.pdf` | 図 |
| `building_layout.csv`・`building_nodes.csv` | 地図（部屋とノードの位置）。表計算ソフトで開いて直せる |
| `logs/` | スクリプトを走らせたときの出力 |
| `docs/` | 上の 5 つの文書の書き出し（Markdown と PDF） |
| `video/` | 動画・GIF・静止画と、説明のページ（今の版） |
| `old_versions/` | 描き直す前の地図の図・動画・数字を版ごとに（`1_5steps/`・`2_4steps/`） |
| `keep_old_version.sh` | 地図・動画を描き直す前に、今のものを `old_versions/` に写すスクリプト |
| `report_overleaf/` | LaTeX の報告書 |

## 計算をやり直すとき

```bash
cd long_term_1121_1127
bash run_all.sh
```

元のデータは `data/` から読む。キャッシュ（`_cache_*`）があるとそれを使い、消すと Excel から読み直して作り直す。
最新の判定だけなら `python3 t37_judge_weekend.py`、地図は `t30_heat.py`・`t31_patterns.py`、動画は `t32_video.py`。
対照実験（T を土日の夜でつくった判定）と比べる図は `t39_control_night.py`。`T37_REF=night` をつけて `t31_patterns.py`・`t32_video.py` を走らせると夜の T で描けるが、同じ名前の図・動画を上書きするので、終わったら `T37_REF` なしで走らせ直す。

## 古い版の残し方

新しい版を作っても、古いものは消さずに残す。作ったものはその都度 GitHub に入れる。

- **文書**：版ごとに新しい文書を作り、`docs/` に番号をつけて書き出す（`01`〜`05`）。古い文書には新しい版へのリンクを入れる。
- **判定**：版ごとに別のスクリプトとキャッシュにする（`t26`→`t34`→`t37`）。古いものもそのまま走る。
- **同じ名前で描き直す地図の図・動画**：描き直す前に `bash keep_old_version.sh <番号_名前>` で `old_versions/` に写す。
- **どの時点のものでも**：GitHub のコミットの一覧（https://github.com/iiyuu1222/iiyuu1222/commits/claude/compassionate-tesla-16olpg ）から、その時のファイルを全部見られる。履歴は書き換えない。

## 入れていないもの

このリポジトリは公開なので、次のものは入れていない。

- ノードの設置図（PDF・画像）：他の人の名前・メールアドレス・機器の MAC アドレスが書かれているため。地図は部屋番号だけで作り直した `building_layout.csv` を使う。
- 論文の PDF：著作権があるため。
- この測定とは別のプロジェクトの資料：まだ公開前のため。
