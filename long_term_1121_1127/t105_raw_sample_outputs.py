"""
t105: what the models put out when the input is ONE 36-s sample of the raw data: the RSSI of the 148 links (148 values,
a missing sample = the last value received before it), as "raw sample" of t95. Every model's probability of "class"
for every room and every 36-s sample of the test week is written out, for all five patterns
(① w1+w2 -> w3, ② w1+w3 -> w2, ③ w2+w3 -> w1, ④ w1 -> w2, ⑤ w1 -> w3).

  input    per 36-s sample inside a period (class days, periods 1-6): 148 values (dBm)
  output   per room and sample a probability of class (0-1); answer 1 when 0.5 or more; scored against the booking of
           the period the sample lies in (class = 1, no booking = 0, other bookings left out)
  models   logistic, tree, rf, xgb, lgbm (one per room), mlp (one network, 12 outputs), usual (no radio); settings t77

Also ml_data/生データ148次元_36秒ごとの答え.xlsx (answers_xlsx(): per sample the 12-digit 0/1 answer of each model).
Output t105_raw_sample_outputs.csv.gz (pattern, day, time, period, per room: truth and the probability of each model),
fig_raw_sample_outputs.pdf (one page per pattern: the MLP probability every 36 s for the 12 rooms and the
bookings; page ① also as fig_raw_sample_outputs_pattern1 .png/.pdf), t105_raw_sample_outputs_numbers.txt
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t77_room01_models as T77
import t95_per_window as T95
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t105_raw_sample_outputs_numbers.txt"))
ROOMS = T70.ROOMS
MODELS = ["logistic", "tree", "rf", "xgb", "lgbm", "mlp"]


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    meta, F = T95.build(J, X, links)["raw sample"]
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
    Y = {r: Yp[r][pidx] for r in ROOMS}
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    per = meta.period.values
    N(f"input: {F.shape[0]} samples x {F.shape[1]} values (148 links)")
    out = []
    for (train, test), pj in zip(T95.PATS, T95.PAT_JA):
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        Pm = T77.deep_probs("mlp", F, None, Ylab, trm, tem)
        D = meta[tem][["day", "period", "sec"]].reset_index(drop=True)
        D.insert(0, "pattern", pj)
        D["time"] = [f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}" for s in D.sec]
        acc = {}
        for j, room in enumerate(ROOMS):
            y = Y[room]
            tr = trm & (y >= 0)
            D[f"{room}|truth"] = y[tem]
            share = {q: (Yp[room][(pmeta.week.isin(train)).values & (pmeta.period == q).values] == 1).mean() for q in range(1, 7)}
            prob = {"usual": np.array([share[q] for q in per[tem]])}
            for k in MODELS:
                prob[k] = Pm[:, j] if k == "mlp" else T77.tab_prob(k, F[tr], y[tr], F[tem])
            for k, p in prob.items():
                D[f"{room}|{k}"] = np.round(p, 4)
                ok = y[tem] >= 0
                r_, n_ = acc.get(k, (0, 0))
                acc[k] = (r_ + int(((p[ok] >= 0.5).astype(int) == y[tem][ok]).sum()), n_ + int(ok.sum()))
        N(f"{pj}: " + ", ".join(f"{k} {100 * r_ / n_:.2f} %" for k, (r_, n_) in acc.items()) + f" ({acc['usual'][1]} room-samples)")
        out.append(D)
    R = pd.concat(out, ignore_index=True)
    R.drop(columns="sec").to_csv(os.path.join(W.HERE, "t105_raw_sample_outputs.csv.gz"), index=False, compression="gzip")
    figure(R)
    N.save()


def figure(R):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import ListedColormap
    import t29_map as M
    M._font()
    cm = plt.get_cmap("RdBu_r")
    tcm = ListedColormap(["#f1dfa8", "#d9d9d9", "#111111"])          # excluded / no booking / class
    with PdfPages(os.path.join(W.HERE, "fig_raw_sample_outputs.pdf")) as pdf:
        for pj in T95.PAT_JA:
            D = R[R.pattern == pj].sort_values(["day", "period", "sec"]).reset_index(drop=True)
            days = list(dict.fromkeys(D.day))
            fig = plt.figure(figsize=(22, 13))
            ax = fig.add_axes([0.07, 0.09, 0.85, 0.82])
            n = len(D)
            img = np.full((len(ROOMS) * 3, n), np.nan)
            tru = np.full((len(ROOMS) * 3, n), np.nan)
            for j, room in enumerate(ROOMS):
                img[3 * j] = D[f"{room}|mlp"].values
                t_ = D[f"{room}|truth"].values
                tru[3 * j + 1] = np.where(t_ == 1, 2, np.where(t_ == 0, 1, 0))
            ax.imshow(np.ma.masked_invalid(img), cmap=cm, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            ax.imshow(np.ma.masked_invalid(tru), cmap=tcm, vmin=0, vmax=2, aspect="auto", interpolation="nearest")
            ax.set_yticks([3 * j + 0.5 for j in range(len(ROOMS))])
            ax.set_yticklabels([f"{r}\n確率／正解" for r in ROOMS], fontsize=8.5)
            starts = D.index[(D.period != D.period.shift()) | (D.day != D.day.shift())]
            for i in starts:
                ax.axvline(i - 0.5, color="#888888", lw=0.4)
            dstart = D.index[D.day != D.day.shift()]
            for i in dstart:
                ax.axvline(i - 0.5, color="#111111", lw=1.4)
            mids = [(D.index[D.day == d].min() + D.index[D.day == d].max()) / 2 for d in days]
            ax.set_xticks(mids)
            ax.set_xticklabels([d[5:].replace("-", "/") for d in days], fontsize=11)
            ax.tick_params(length=0)
            ax2 = ax.secondary_xaxis("top")
            pm = [(D.index[(D.day == d) & (D.period == p)].min() + D.index[(D.day == d) & (D.period == p)].max()) / 2
                  for d in days for p in range(1, 7) if ((D.day == d) & (D.period == p)).any()]
            ax2.set_xticks(pm)
            ax2.set_xticklabels([f"{p}" for d in days for p in range(1, 7) if ((D.day == d) & (D.period == p)).any()], fontsize=7)
            ax2.tick_params(length=0)
            cax = fig.add_axes([0.935, 0.3, 0.01, 0.4])
            cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm), cax=cax)
            cb.set_label("全結合ネットワークの「授業あり」の確率（0.5 以上で 1）", fontsize=9)
            tr, te = {"①": ("第1・2週", "第3週"), "②": ("第1・3週", "第2週"), "③": ("第2・3週", "第1週"),
                      "④": ("第1週", "第2週"), "⑤": ("第1週", "第3週")}[pj]
            fig.text(0.07, 0.955, f"{pj} {tr}で学習 → {te}でテスト：生データ 148 次元（36 秒ごとの 1 サンプル）を入れたときの出力", fontsize=14)
            fig.text(0.07, 0.03, "各部屋の上の帯＝36 秒ごとの確率（青＝授業なし寄り、赤＝授業あり寄り）、下の帯＝正解（黒＝授業、灰色＝予約なし、うすい黄色＝ほかの予約で数えない）。"
                                 "横は授業日 5 日 × 1〜6 限の中の 36 秒ごと（休み時間は入れない）、上の数字は時限。", fontsize=9.5)
            pdf.savefig(fig)
            if pj == "①":
                save(fig, "fig_raw_sample_outputs_pattern1")
            plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:                  # redraw from the saved outputs
        R = pd.read_csv(os.path.join(W.HERE, "t105_raw_sample_outputs.csv.gz"), dtype={"day": str})
        R["sec"] = [int(h) * 3600 + int(m) * 60 + int(x) for h, m, x in (t_.split(":") for t_ in R.time)]
        figure(R)
    else:
        main()


def answers_xlsx():
    """one sheet per pattern: per 36-s sample the 12-digit answer of each model (rooms in the order of ROOMS) and the truth"""
    R = pd.read_csv(os.path.join(W.HERE, "t105_raw_sample_outputs.csv.gz"), dtype={"day": str})
    names = {"usual": "電波なし", "logistic": "ロジスティック回帰", "tree": "決定木", "rf": "ランダムフォレスト", "xgb": "XGBoost",
             "lgbm": "LightGBM", "mlp": "全結合ネットワーク"}
    path = os.path.join(W.HERE, "ml_data", "生データ148次元_36秒ごとの答え.xlsx")
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame({"説明": [
            "入力：36 秒ごとの 1 サンプル＝148 本のリンクの受信信号強度（dBm、欠けたところは直前の値）。",
            "出力：12 部屋それぞれの「授業ありの確率」を 0.5 で区切った 0/1 を、次の部屋の順に 12 桁で並べた。",
            "部屋の順：" + "、".join(ROOMS),
            "正解：1＝授業、0＝予約なし、-＝ほかの予約（数えない）。",
            "パターン：① 第1・2週で学習→第3週、② 第1・3週→第2週、③ 第2・3週→第1週、④ 第1週→第2週、⑤ 第1週→第3週。",
            "確率そのものは t105_raw_sample_outputs.csv.gz。"]}).to_excel(xw, sheet_name="説明", index=False)
        for pj in T95.PAT_JA:
            D = R[R.pattern == pj]
            out = pd.DataFrame({"日付": D.day, "時刻": D.time, "時限": D.period})
            out["正解"] = ["".join("-" if v < 0 else str(int(v)) for v in row) for row in D[[f"{r}|truth" for r in ROOMS]].values]
            for k, nm in names.items():
                out[nm] = ["".join(str(int(v >= 0.5)) for v in row) for row in D[[f"{r}|{k}" for r in ROOMS]].values]
            out.to_excel(xw, sheet_name=f"パターン{pj}", index=False)
    return path
