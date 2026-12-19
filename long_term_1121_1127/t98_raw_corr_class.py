"""
t98: the correlation of the RAW data (the RSSI itself, dBm) for every pair of links, in class time only, shown as
matrices and distributions. Same links (199 with >= 5 % of samples received) and pairs as t85/t97; the correlations
are those of t97 (t97_link_pairs_class.csv), plus the class time with the mean of each link in each day x period
taken away (the RSSI moves inside a period only).
Times: class = class days inside periods 1-6; break = class days, breaks; weekend = Sat/Sun at the period times;
night = 1:00-5:00.

Output fig_raw_corr_class (.png/.pdf), t98_raw_corr_class_numbers.txt, t98_raw_corr_class_top.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t85_link_corr_all as T85
import t97_link_corr_class as T97
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t98_raw_corr_class_numbers.txt"))
TIMES = ["class", "break", "weekend class", "night"]
TIME_JA = {"class": "授業時間", "break": "休み時間", "weekend class": "土日の同じ時間", "night": "夜（1〜5時）", "class within": "授業時間・時限の中だけ"}


def pct(x):
    return f"{100 * x:.2f} %"


def main():
    out = pd.read_csv(os.path.join(W.HERE, "t97_link_pairs_class.csv"))
    t, X = W.data()
    X = X.astype(float)
    keep = [c for c in X.columns if X[c].notna().mean() >= 0.05]
    X = X[keep]
    d = np.asarray(t.strftime("%Y-%m-%d"))
    sec = np.asarray(t.hour * 3600 + t.minute * 60 + t.second)
    cm = np.isin(d, W.CLASS_DAYS) & T97.inside(sec, list(W.PERIODS.values()), False)
    pid = np.full(len(sec), -1)
    for j, (a, b) in enumerate(W.PERIODS.values()):
        pid[(sec >= W.hm(a)) & (sec < W.hm(b))] = j
    g = (pd.Series(d[cm]) + "_" + pd.Series(pid[cm]).astype(str)).values
    S = pd.DataFrame(X.values[cm])
    r, n = T85.pair_corr((S - S.groupby(g).transform("mean")).values)
    iu = np.triu_indices(len(keep), 1)
    assert list(out.a) == list(np.array(keep)[iu[0]])
    out["level|class within"] = r[iu]
    N(f"links {len(keep)}, pairs {len(out)}; class time {int(cm.sum())} samples")
    for tm in TIMES + ["class within"]:
        v = out[f"level|{tm}"].dropna()
        N(f"[{tm}] pairs {len(v)}: mean {v.mean():.3f}, median {v.median():.3f}, mean |r| {v.abs().mean():.3f}, "
          f"r >= 0.5 {pct((v >= 0.5).mean())}, r >= 0.3 {pct((v >= 0.3).mean())}, r <= -0.3 {pct((v <= -0.3).mean())}, |r| >= 0.3 {pct((v.abs() >= 0.3).mean())}")
        for k in T85.KINDS:
            z = out[out.kind == k][f"level|{tm}"].dropna()
            N(f"[{tm}]   {k} ({len(z)}): mean {z.mean():.3f}, mean |r| {z.abs().mean():.3f}, |r| >= 0.3 {pct((z.abs() >= 0.3).mean())}")
    z = out.dropna(subset=["level|class"]).copy()
    z = z[~((z.a == "8-7") & (z.b == "18-7"))]           # 18-7 is a copy of 8-7 (t97)
    cols = ["a", "b", "kind", "level|class", "level|class within", "level|break", "level|weekend class", "level|night"]
    top = pd.concat([z.sort_values("level|class", ascending=False).head(20), z.sort_values("level|class").head(20)])[cols]
    top.to_csv(os.path.join(W.HERE, "t98_raw_corr_class_top.csv"), index=False, float_format="%.3f")
    N("highest in class time: " + ", ".join(f"{r.a}&{r.b} {r['level|class']:.2f} (night {r['level|night']:.2f})" for _, r in z.sort_values("level|class", ascending=False).head(12).iterrows()))
    N("lowest in class time: " + ", ".join(f"{r.a}&{r.b} {r['level|class']:.2f} (night {r['level|night']:.2f})" for _, r in z.sort_values("level|class").head(8).iterrows()))
    N("highest inside a period: " + ", ".join(f"{r.a}&{r.b} {r['level|class within']:.2f}" for _, r in z.sort_values("level|class within", ascending=False).head(12).iterrows()))
    diff = (z["level|class"] - z["level|weekend class"]).dropna()
    N(f"class minus weekend: mean {diff.mean():+.3f}; pairs whose |r| is smaller in class time {pct((z['level|class'].abs() < z['level|weekend class'].abs()).mean())}")
    figure(out, keep)
    N.save()


def figure(out, keep):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig = plt.figure(figsize=(15, 13.5))
    gs = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.25)
    floor = {**{x: 2 for x in (3, 4, 6, 7, 8, 9)}, **{x: 3 for x in (10, 11, 12, 13, 18, 22)}, **{x: 4 for x in (14, 15, 16, 17, 23, 24)}}
    order = sorted(keep, key=lambda l: (floor[int(l.split("-")[0])], int(l.split("-")[0]), int(l.split("-")[1])))
    idx = {l: i for i, l in enumerate(order)}
    for c_, (col, ttl) in enumerate((("level|class", "(a) 授業時間"), ("level|class within", "(b) 授業時間・時限の中の動きだけ"),
                                     ("level|weekend class", "(c) 土日の同じ時間"))):
        a_ = fig.add_subplot(gs[c_ // 2, c_ % 2])
        Mx = np.full((len(order), len(order)), np.nan)
        for a, b, v in zip(out.a, out.b, out[col]):
            Mx[idx[a], idx[b]] = Mx[idx[b], idx[a]] = v
        im = a_.imshow(Mx, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
        senders = [int(l.split("-")[0]) for l in order]
        ticks = [i for i in range(len(order)) if i == 0 or senders[i] != senders[i - 1]]
        a_.set_xticks(ticks); a_.set_xticklabels([str(senders[i]) for i in ticks], fontsize=6.5)
        a_.set_yticks(ticks); a_.set_yticklabels([str(senders[i]) for i in ticks], fontsize=6.5)
        a_.set_xlabel("リンク（送る側のノードの番号の順、2→3→4階）", fontsize=9)
        fig.colorbar(im, ax=a_, fraction=0.045)
        a_.set_title(ttl, fontsize=11, loc="left")
    a_ = fig.add_subplot(gs[1, 1])
    cols = {"class": "#d0632b", "class within": "#f0a35e", "break": "#7a3b9a", "weekend class": "#6f9fd8", "night": "#9aa4b1"}
    for tm in ["class", "class within", "break", "weekend class", "night"]:
        v = out[f"level|{tm}"].dropna()
        a_.hist(v, bins=np.arange(-1, 1.01, 0.05), histtype="step", lw=2, color=cols[tm], label=TIME_JA[tm], density=True)
    a_.set_xlabel("相関（すべての組）"); a_.set_ylabel("割合（密度）")
    a_.legend(frameon=False, fontsize=8.5)
    a_.set_title("(d) 相関の分布", fontsize=11, loc="left")
    for sp in ("top", "right"):
        a_.spines[sp].set_visible(False)
    fig.suptitle("生データ（受信の強さそのもの）のリンクどうしの相関", fontsize=13, x=0.02, y=0.93, ha="left")
    save(fig, "fig_raw_corr_class")


if __name__ == "__main__":
    main()
