"""
t89: write out every table that goes into the machine learning of the 0/1 room answer (the "no future of the same day"
form of t81/t86), so that it can be checked by hand. Output folder ml_data/:

  ml_dataset.xlsx
    説明              what each sheet and column is
    正解ラベル         90 class-day periods x 12 rooms: 1 = class (>= half the period), 0 = no booking, blank = left out
    予約の種類         the same with the kind: 授業 / 予約なし / 授業以外の予約 / 一部だけ予約
    加工した入力       90 periods x 444 values (148 links x 揺れ, 強さの変化, 休み時間の揺れ)
    リンクと閾値T      the 148 links: sender, receiver, floors, places, T (dB), median RSSI, share received
    学習とテストの組   the five tests and the rows they use
    計算例             one period and one link worked through with the real numbers
  ml_raw_input.xlsx    raw input: for each of the 90 periods, the 183-184 samples of 36 s from 10 min before the start to
                       the end of the period, 148 link columns (dBm as measured, blank = nothing received)
  ml_processed_input.csv, ml_labels.csv, ml_raw_input.csv   the same tables as CSV

Values (link l, period from a to b, 10-min windows of 17 samples stamped at their first sample):
  揺れ          mean over the windows inside [a, b] of log(SD / T_l)
  強さの変化    mean RSSI over [a, b) minus the median RSSI of 7:00-8:30 of the same day
  休み時間の揺れ mean over the windows overlapping the break before the period (and ending by b) of log(SD / T_l)
  SD = standard deviation of the 17 samples (>= 5 received, floored at 0.3 dB); T_l = 99th percentile of the SDs of
  link l on the weekend daytime (9:00-18:40) of the 6 weekend days.

Output ml_data/*, t89_export_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t78_other_targets as T78
import t81_no_future as T81

OUT = os.path.join(W.HERE, "ml_data")
N = W.Notes(os.path.join(W.HERE, "t89_export_numbers.txt"))
ROOMS = T70.ROOMS
KIND_JA = {"class": "授業", "none": "予約なし", "other": "授業以外の予約", "partial": "一部だけ予約"}
WD = "月火水木金土日"
EXAMPLE = ("2026-12-08", 2, "9-8")        # Tuesday, period 2 (10:50-12:30), node 9 (in room 5251) -> node 8 (corridor)


def main():
    os.makedirs(OUT, exist_ok=True)
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links_all = list(J["links"])
    cols = np.where(J["all"])[0]
    links = [links_all[c] for c in cols]
    raw_all = X[links_all].values.astype(float)
    T = J["T"].astype(float)
    meta, F = T81.features(J, raw_all, cols, T, 100)
    meta["曜日"] = [WD[pd.Timestamp(d).dayofweek] for d in meta.day]
    head = pd.DataFrame({"日付": meta.day, "曜日": meta["曜日"], "週": meta.week.str.replace("w", "第") + "週",
                         "時限": meta.period, "時限の時刻": [f"{W.PERIODS[p][0]}-{W.PERIODS[p][1]}" for p in meta.period]})
    n = len(links)
    names = [f"揺れ|{l}" for l in links] + [f"強さの変化|{l}" for l in links] + [f"休み時間の揺れ|{l}" for l in links]
    Fin = pd.concat([head, pd.DataFrame(F, columns=names).round(4)], axis=1)
    Y = T70.labels(S, meta)
    C = T78.categories(S, meta)
    lab = pd.concat([head, pd.DataFrame({r: np.where(Y[r] == 1, 1, np.where(Y[r] == 0, 0, np.nan)) for r in ROOMS})], axis=1)
    kind = pd.concat([head, pd.DataFrame({r: [KIND_JA[c] for c in C[r]] for r in ROOMS})], axis=1)
    nodes = pd.read_csv(os.path.join(W.HERE, "building_nodes.csv")).set_index("node")
    rawv = X[links].values.astype(float)
    lk = pd.DataFrame({"リンク": links,
                       "送る側": [int(l.split("-")[0]) for l in links], "受ける側": [int(l.split("-")[1]) for l in links]})
    lk["送る側の階"] = [int(nodes.loc[s].floor) for s in lk["送る側"]]
    lk["受ける側の階"] = [int(nodes.loc[r].floor) for r in lk["受ける側"]]
    lk["送る側の場所"] = [nodes.loc[s].place_ja for s in lk["送る側"]]
    lk["受ける側の場所"] = [nodes.loc[r].place_ja for r in lk["受ける側"]]
    lk["閾値T（dB）"] = T[cols].round(4)
    lk["受信の強さの中央値（dBm）"] = np.nanmedian(rawv, 0)
    lk["受け取れた割合（%）"] = (100 * np.isfinite(rawv).mean(0)).round(2)
    # raw input
    d, s = J["d"], J["sec"]
    rows = []
    for r in meta.itertuples():
        dm = np.where(d == r.day)[0]
        a = W.hm(W.PERIODS[r.period][0]) - 600
        idx = dm[(s[dm] >= a) & (s[dm] < W.hm(W.PERIODS[r.period][1]))]
        idx = idx[np.argsort(s[idx])]
        for k_, i in enumerate(idx):
            sec = int(s[i])
            rows.append([r.day, WD[pd.Timestamp(r.day).dayofweek], r.period, k_ + 1,
                         f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}",
                         "前の休み時間" if sec < W.hm(W.PERIODS[r.period][0]) else "時限中"] + list(rawv[i]))
    Raw = pd.DataFrame(rows, columns=["日付", "曜日", "時限", "番号", "時刻", "区分"] + links)
    # splits
    sp = []
    for train, test in T70.SCHEMES:
        sp.append({"学習に使う週": "・".join(w.replace("w", "第") + "週" for w in train), "テストの週": test.replace("w", "第") + "週",
                   "学習の時限の数（1部屋あたり最大）": 30 * len(train), "テストの時限の数（1部屋あたり最大）": 30,
                   "まとめ方": "2週で学習（3通りの合計）" if len(train) == 2 else "1週で学習（2通りの合計）"})
    Sp = pd.DataFrame(sp)
    # worked example
    Ex = example(J, X, T, links_all, meta, F, links, Y)
    desc = description(len(meta), n, len(Raw))
    with pd.ExcelWriter(os.path.join(OUT, "ml_dataset.xlsx")) as xw:
        desc.to_excel(xw, sheet_name="説明", index=False)
        lab.to_excel(xw, sheet_name="正解ラベル", index=False)
        kind.to_excel(xw, sheet_name="予約の種類", index=False)
        Fin.to_excel(xw, sheet_name="加工した入力", index=False)
        lk.to_excel(xw, sheet_name="リンクと閾値T", index=False)
        Sp.to_excel(xw, sheet_name="学習とテストの組", index=False)
        Ex.to_excel(xw, sheet_name="計算例", index=False)
    with pd.ExcelWriter(os.path.join(OUT, "ml_raw_input.xlsx")) as xw:
        Raw.to_excel(xw, sheet_name="生データの入力", index=False)
    Fin.to_csv(os.path.join(OUT, "ml_processed_input.csv"), index=False, encoding="utf-8-sig")
    lab.to_csv(os.path.join(OUT, "ml_labels.csv"), index=False, encoding="utf-8-sig")
    Raw.to_csv(os.path.join(OUT, "ml_raw_input.csv"), index=False, encoding="utf-8-sig", float_format="%.0f")
    cnt = {k: int(sum((C[r] == k).sum() for r in ROOMS)) for k in KIND_JA}
    N(f"periods {len(meta)} (15 class days x 6), rooms 12 -> room-periods {12 * len(meta)}: " +
      ", ".join(f"{KIND_JA[k]} {v}" for k, v in cnt.items()) + f"; used (1 or 0) {cnt['class'] + cnt['none']}")
    N(f"processed input: {len(meta)} rows x {F.shape[1]} values; missing {100 * np.isnan(F).mean():.2f} %")
    N(f"raw input: {len(Raw)} rows ({len(meta)} periods x 183-184 samples) x {n} links; not received {100 * np.isnan(Raw[links].values).mean():.2f} %")
    N(f"T: median {np.median(T[cols]):.3f} dB (range {T[cols].min():.3f}-{T[cols].max():.3f})")
    for r in Ex.itertuples():
        N(f"example: {r[1]} = {r[2]}")
    N.save()


def example(J, X, T, links_all, meta, F, links, Y):
    day, p, l = EXAMPLE
    j = links_all.index(l)
    k = links.index(l)
    n = len(links)
    d, s = J["d"], J["sec"]
    a, b = (W.hm(x) for x in W.PERIODS[p])
    raw = X[l].values.astype(float)
    dm = d == day
    early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
    inside = dm & (s >= a) & (s + W.WIN <= b)
    during = dm & (s >= a) & (s < b)
    g0, g1 = T70.GAPS[p][0]
    brk = dm & (s < W.hm(g1)) & (s + W.WIN > W.hm(g0)) & (s + W.WIN <= b)
    v = J["v"][:, j].astype(float)
    row = int(np.where((meta.day == day) & (meta.period == p))[0][0])
    first = np.where(inside)[0][0]
    w17 = raw[first:first + 17]

    def hms(x):
        return f"{int(x) // 3600:02d}:{int(x) % 3600 // 60:02d}:{int(x) % 60:02d}"
    items = [
        ("例", f"{day}（火）2限 10:50〜12:30、リンク {l}（ノード9＝教室5251の中 → ノード8＝2階の中央の廊下）"),
        ("このリンクの閾値 T", f"{T[j]:.4f} dB（土日6日の昼 9:00〜18:40 の10分の窓の標準偏差の、上位1%の値）"),
        ("① 揺れ：時限の中の窓の数", f"{int(inside.sum())} 個（{hms(s[inside].min())} 始まり 〜 {hms(s[inside].max())} 始まり。窓は17サンプル＝9.6分で、12:30までに終わるもの）"),
        ("① 最初の窓の17サンプル（dBm）", "、".join("欠" if not np.isfinite(x) else f"{x:.0f}" for x in w17)),
        ("① 最初の窓の標準偏差", f"{v[first]:.4f} dB → SD/T ＝ {v[first] / T[j]:.4f} → log ＝ {np.log(v[first] / T[j]):.4f}"),
        ("① 窓ごとの log(SD/T) の平均（＝揺れ）", f"{np.nanmean(np.log(np.maximum(v[inside], 1e-3) / T[j])):.4f}（表の値 {F[row, k]:.4f}）"),
        ("② 朝 7:00〜8:30 の受信の強さの中央値", f"{np.nanmedian(raw[early]):.1f} dBm（{int(np.isfinite(raw[early]).sum())} サンプル）"),
        ("② 時限中 10:50〜12:30 の受信の強さの平均", f"{np.nanmean(raw[during]):.4f} dBm（{int(np.isfinite(raw[during]).sum())} サンプル）"),
        ("② 強さの変化", f"{np.nanmean(raw[during]):.4f} − ({np.nanmedian(raw[early]):.1f}) ＝ {np.nanmean(raw[during]) - np.nanmedian(raw[early]):.4f} dB（表の値 {F[row, n + k]:.4f}）"),
        ("③ 前の休み時間 10:40〜10:50 に重なる窓の数", f"{int(brk.sum())} 個（{hms(s[brk].min())} 始まり 〜 {hms(s[brk].max())} 始まり）"),
        ("③ 休み時間の揺れ", f"{np.nanmean(np.log(np.maximum(v[brk], 1e-3) / T[j])):.4f}（表の値 {F[row, 2 * n + k]:.4f}）"),
        ("正解ラベル（5251）", f"{int(Y['5251'][row])}（1＝授業あり）"),
    ]
    return pd.DataFrame(items, columns=["項目", "値"])


def description(nper, nlink, nraw):
    rows = [
        ("全体", "授業日15日（11/23〜27、11/30〜12/4、12/7〜11）× 1〜6限 ＝ 90 時限。部屋は予約が分かる12部屋。1部屋・1時限が1問。"),
        ("正解ラベル", "1＝その時限の半分以上が授業、0＝予約なし、空欄＝授業以外の予約か一部だけ予約（学習にもテストにも使わない）。予約システムの予約から作った。"),
        ("予約の種類", "正解ラベルのもとになった予約の種類。"),
        ("加工した入力", f"{nper} 行 × {3 * nlink} 列。列名は「値の種類|リンク」。リンク a-b は、ノード a が送りノード b が受けた電波。同じ日の未来は使わない（時限の終わりまでと、前の休み時間だけ）。"),
        ("　揺れ", "時限の中の10分の窓（17サンプル）ごとに、受信の強さの標準偏差 SD を出し、log(SD／T) を平均した値。0より大きいと、土日の昼のふだんの揺れより大きい。"),
        ("　強さの変化", "時限中の受信の強さの平均 − 同じ日の朝7:00〜8:30の中央値（dB）。マイナスなら朝より弱い。"),
        ("　休み時間の揺れ", "時限の前の休み時間に重なる10分の窓の log(SD／T) の平均。1限は8:30〜9:00、2限は10:40〜10:50、3限は12:30〜13:20（昼休み）、4限は15:00〜15:10、5限は16:50〜17:00、6限は18:40〜18:50。"),
        ("　欠けた値", "窓は17サンプル中5つ以上受け取れたときだけ計算。時限まるごと値がないとき（0.95%）は、モデルの中で学習の週の中央値で埋める。この表は埋める前の値（空欄）。"),
        ("リンクと閾値T", "使った148本のリンク（3週とも、土日の昼と平日の昼の半分以上で揺れが計算できたもの）。T は土日6日の昼 9:00〜18:40 の10分の窓の SD の上位1%の値。"),
        ("生データの入力（別ファイル ml_raw_input.xlsx）", f"{nraw} 行（90時限 × 183〜184サンプル）× 148列。時限の10分前〜時限の終わりの、36秒ごとの受信の強さ（dBm、測ったまま）。空欄＝受け取れなかった（モデルでは直前の値で埋める）。110分を36秒で区切るので、時限によって183か184サンプルになる（モデルは最初の183を使う）。"),
        ("学習とテストの組", "2週で学習して残り1週でテスト（3通り）と、1週で学習（2通り）。"),
        ("計算例", "1つの時限・1本のリンクについて、加工した入力の3つの値を実際の数字で計算したもの。"),
        ("使っていないもの", "環境センサーのシート、土日の時限（閾値 T を作るのにだけ使う）、夜。"),
    ]
    return pd.DataFrame(rows, columns=["シート・列", "説明"])


if __name__ == "__main__":
    main()
