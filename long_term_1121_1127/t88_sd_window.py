"""
t88: is the 10-min window for the SD (17 samples of 36 s) a good length? The 0/1 room answer (t81 "past 100": no data
from the future of the same day, one T for all weeks) with the SD window set to
  5 samples (2.4 min), 9 (4.8 min), 17 (9.6 min, used so far), 33 (19.2 min), 50 (29.4 min).
For each length: windows slide by 1 sample and are stamped at their first sample; an SD needs >= 30 % of the samples
received (5 of 17 as before); SD floored at 0.3 dB; T per link = 99th percentile of the SDs of the weekend daytime
windows (9:00-18:40, all 6 weekend days); values per link:
  sd   mean log(SD/T) of the windows inside the period (complete by its end)
  lev  mean RSSI of the period minus the 7:00-8:30 median of the same day (does not depend on the window)
  brk  mean log(SD/T) of the windows overlapping the break BEFORE the period and complete by the end of the period
148 links, 444 values. Models: logistic regression, random forest, deep learning MLP (settings as t77); also the
two SD values alone (sd + brk, 296 values) to see the window without the level. All five tests.
Scores pooled over rooms and tests: 0/1 accuracy, within-period AUC.

Output fig_sd_window (.png/.pdf), t88_sd_window_numbers.txt, t88_sd_window.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
from common import save

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t88_sd_window_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
LENGTHS = [5, 9, 17, 33, 50]
MODELS = ["logistic", "rf", "mlp"]
WEEKEND = [d for d in sum(W.WEEKS.values(), []) if d not in W.CLASS_DAYS]


def pct(x):
    return f"{100 * x:.2f} %"


def features(J, R, V, T, L):
    win = (L - 1) * 36
    lsd = np.log(np.maximum(V, 1e-3) / T[None, :])
    d, s = J["d"], J["sec"]
    rows, feats = [], []
    for day in W.CLASS_DAYS:
        dm = d == day
        early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
        base = np.nanmedian(R[early], 0)
        for p, (a, b) in W.PERIODS.items():
            end = W.hm(b)
            inside = dm & (s >= W.hm(a)) & (s + win <= end)
            during = dm & (s >= W.hm(a)) & (s < end)
            g0, g1 = T70.GAPS[p][0]
            brk = dm & (s < W.hm(g1)) & (s + win > W.hm(g0)) & (s + win <= end)
            feats.append(np.concatenate([np.nanmean(lsd[inside], 0), np.nanmean(R[during], 0) - base, np.nanmean(lsd[brk], 0)]))
            rows.append(dict(day=day, week=W.week_of(day), period=p))
    return pd.DataFrame(rows), np.array(feats)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    Xl = X[links].astype(float)
    R = Xl.values
    d, s = J["d"], J["sec"]
    rows = []
    meta0 = None
    for L in LENGTHS:
        mv = max(2, int(np.ceil(0.3 * L)))
        V = mlfeat.roll(Xl, L, mv).std().clip(lower=W.FLOOR_DB).values
        ref = np.isin(d, WEEKEND) & (s >= W.hm("09:00")) & (s + (L - 1) * 36 < W.hm("18:40"))
        T = np.nanpercentile(V[ref], W.Q, axis=0)
        meta, F = features(J, R, V, T, L)
        if meta0 is None:
            meta0 = meta
            Y = T70.labels(S, meta)
            Ylab = np.c_[[Y[r] for r in ROOMS]].T
            per = meta.period.values
        n = len(links)
        sets = {"all three": F, "sd+brk": np.c_[F[:, :n], F[:, 2 * n:]]}
        N(f"window {L} samples ({(L - 1) * 36 / 60:.1f} min, >= {mv} received): SD valid {pct(np.isfinite(V).mean())}, "
          f"median T {np.nanmedian(T):.2f} dB, period values missing {pct(np.isnan(F).mean())}")
        for sname, Fs in sets.items():
            for train, test in SCHEMES:
                trm, tem = meta.week.isin(train).values, (meta.week == test).values
                Pm = T77.deep_probs("mlp", Fs, None, Ylab, trm, tem)
                for j, room in enumerate(ROOMS):
                    y = Y[room]
                    tr = trm & (y >= 0)
                    ok = y[tem] >= 0
                    if not tr.any() or not ok.any():
                        continue
                    yt = y[tem][ok]
                    prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean()),
                            "logistic": T77.tab_prob("logistic", Fs[tr], y[tr], Fs[tem]),
                            "rf": T77.tab_prob("rf", Fs[tr], y[tr], Fs[tem]),
                            "mlp": Pm[:, j]}
                    for k, p in prob.items():
                        rows.append(dict(L=L, values=sname, train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                         right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                         within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
            N(f"  window {L}: {sname} done")
        pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t88_sd_window.csv"), index=False, float_format="%.4f")
    Rr = pd.DataFrame(rows)
    Rr.to_csv(os.path.join(W.HERE, "t88_sd_window.csv"), index=False, float_format="%.4f")
    for sch, two in (("two weeks", True), ("one week", False)):
        for grp in ("all 12 rooms", "node rooms", "other rooms"):
            x = Rr[Rr.train.str.contains(r"\+") == two]
            x = x[x.room.isin(NODE_ROOMS)] if grp == "node rooms" else (x[~x.room.isin(NODE_ROOMS)] if grp == "other rooms" else x)
            for sname in ("all three", "sd+brk"):
                for L in LENGTHS:
                    z = x[(x.L == L) & (x["values"] == sname)]
                    N(f"[{sch}] {grp}: {sname}, window {L}: " + ", ".join(
                        f"{k} {pct(z[z.model == k].right.sum() / z[z.model == k].n.sum())} AUC {z[z.model == k].within_auc.mean():.3f}"
                        for k in MODELS))
    figure(Rr)
    N.save()


def figure(Rr=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if Rr is None:
        Rr = pd.read_csv(os.path.join(W.HERE, "t88_sd_window.csv"), dtype={"room": str})
    x = Rr[Rr.train.str.contains(r"\+")]
    mins = [(L - 1) * 36 / 60 for L in LENGTHS]
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.6))
    cols = {"logistic": "#9aa4b1", "rf": "#3f8f4f", "mlp": "#d0632b"}
    lab = {"logistic": "ロジスティック回帰", "rf": "ランダムフォレスト", "mlp": "DL：全結合（MLP）"}
    z = x[(x.model == "usual") & (x.L == LENGTHS[0]) & (x["values"] == "all three")]
    base = z.right.sum() / z.n.sum()
    for a_, (m, ttl) in zip(ax, (("acc", "0/1 の正解率（%）"), ("auc", "同じ時限どうしの AUC"))):
        for k in MODELS:
            for sname, ls, mk in (("all three", "-", "o"), ("sd+brk", "--", "s")):
                v = []
                for L in LENGTHS:
                    zz = x[(x.L == L) & (x["values"] == sname) & (x.model == k)]
                    v.append(zz.right.sum() / zz.n.sum() if m == "acc" else zz.within_auc.mean())
                a_.plot(mins, v, ls, marker=mk, color=cols[k], lw=2 if sname == "all three" else 1.2, ms=6,
                        label=f"{lab[k]}（{'3つの値' if sname == 'all three' else '揺れ2つだけ'}）")
                if sname == "all three" and k == "logistic":
                    for mm, vv in zip(mins, v):
                        a_.text(mm, vv + (0.002 if m == "acc" else 0.003), f"{100 * vv:.1f}" if m == "acc" else f"{vv:.3f}",
                                ha="center", fontsize=7.5, color=cols[k])
        if m == "acc":
            a_.axhline(base, color="#111111", lw=1.1, ls=":")
            a_.text(mins[-1], base + 0.002, f"電波なし {100 * base:.1f}", ha="right", fontsize=9)
            a_.set_yticks(np.arange(0.74, 0.86, 0.02)); a_.set_yticklabels([f"{int(round(100 * t_))}" for t_ in np.arange(0.74, 0.86, 0.02)])
        a_.axvline(9.6, color="#bbbbbb", lw=6, alpha=0.4, zorder=0)
        a_.set_xticks(mins); a_.set_xticklabels([f"{mm:.1f}分\n（{L}個）" for mm, L in zip(mins, LENGTHS)])
        a_.set_xlabel("揺れ（標準偏差）を計算する窓の長さ（灰色＝これまでの10分）")
        a_.set_title(f"{ttl}、12部屋（2週で学習、3テスト）", fontsize=11, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8, loc="lower right", ncol=1)
    fig.tight_layout()
    save(fig, "fig_sd_window")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
