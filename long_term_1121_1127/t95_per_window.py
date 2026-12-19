"""
t95: the 0/1 room answer WITHOUT summarising a period: one answer per 10-min window (processed values) and one answer
per 36-s sample (raw values). The answer of a window/sample is scored against the booking of the period it lies in.

Inputs (148 links, no data after the end of the window or sample):
  processed, window = 17 samples (9.6 min), per link 3 values = 444:
    揺れ             log(SD / T) of the window
    強さの変化       mean RSSI of the window's samples minus the 7:00-8:30 median of the same day
    直前の10分の揺れ log(SD / T) of the window just before (the 17 samples ending where this window starts); for the
                     first window of a period this is the break before the period
    SD needs >= 5 of 17 samples received; a missing value = its median in the training rows
    (a) sliding windows, moved by 1 sample (an answer every 36 s, each from 10 min of data; the standing rule)
    (b) windows that do not overlap: from the start of the period, every 17 samples (an answer every 10 min)
    each with the 3 values (444) and with 2 values (296, without 直前の10分の揺れ)
  raw, one 36-s sample = the RSSI of the 148 links (148 values), a missing value = the last value received before it
Only windows/samples wholly inside a period (class days, periods 1-6) are used; rooms and labels as t72 (class = 1,
no booking = 0, other bookings left out).
Patterns ① w1+w2 -> w3, ② w1+w3 -> w2, ③ w2+w3 -> w1, ④ w1 -> w2, ⑤ w1 -> w3, never pooled.
Models (settings as t77): logistic regression, decision tree, random forest, XGBoost, LightGBM, MLP. SVM is left out
(about 10,000 training rows per room make it too slow).
Scores per pattern: accuracy over the test windows/samples of the 12 rooms; within-period AUC (only windows/samples of
the same period number compared; mean over rooms); "no radio" = the period's share of class in the training weeks.

Output t95_per_window.csv, t95_per_window_numbers.txt, fig_per_window (.png/.pdf)
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
from common import save

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t95_per_window_numbers.txt"))
ROOMS, NODE_ROOMS = T70.ROOMS, T70.NODE_ROOMS
PATS = [(("w1", "w2"), "w3"), (("w1", "w3"), "w2"), (("w2", "w3"), "w1"), (("w1",), "w2"), (("w1",), "w3")]
PAT_JA = ["①", "②", "③", "④", "⑤"]
MODELS = ["logistic", "tree", "rf", "xgb", "lgbm", "mlp"]
VARIANTS = ["window slide 3", "window slide 2", "window 10min 3", "window 10min 2", "raw sample"]
VAR_JA = {"window slide 3": "窓（36秒ずつずらす）・3つの値", "window slide 2": "窓（36秒ずつずらす）・2つの値（直前の10分なし）",
          "window 10min 3": "窓（10分ずつ、重ねない）・3つの値", "window 10min 2": "窓（10分ずつ、重ねない）・2つの値（直前の10分なし）",
          "raw sample": "生データ・36秒ごと"}


def pct(x):
    return f"{100 * x:.2f} %"


def within_auc(y, p, per):
    num = den = 0.0
    for q in np.unique(per):
        m = per == q
        yy = y[m]
        if 0 < yy.sum() < len(yy):
            npos, nneg = yy.sum(), len(yy) - yy.sum()
            num += roc_auc_score(yy, p[m]) * npos * nneg
            den += npos * nneg
    return num / den if den else np.nan


def build(J, X, links):
    d, s = J["d"], J["sec"]
    Xl = X[links].astype(float)
    R = Xl.values
    cols = [list(J["links"]).index(l) for l in links]
    V = J["v"][:, cols].astype(float)
    T = J["T"][cols].astype(float)
    lsd = np.log(np.maximum(V, 1e-3) / T[None, :])
    lsd[~np.isfinite(V)] = np.nan
    wmean = mlfeat.roll(Xl, W.L, W.MIN_VALID).mean().values
    prev = np.full_like(lsd, np.nan)
    prev[W.L - 1:] = lsd[:-(W.L - 1)]          # window starting 16 samples earlier ends where this one starts
    Rf = Xl.ffill().fillna(-105.0).values
    rows = {"window slide": [], "window 10min": [], "raw sample": []}
    feats = {"window slide": [], "window 10min": [], "raw sample": []}
    for day in W.CLASS_DAYS:
        dm = np.where(d == day)[0]
        early = dm[(s[dm] >= W.hm("07:00")) & (s[dm] < W.hm("08:30"))]
        base = np.nanmedian(R[early], 0)
        for p, (a, b) in W.PERIODS.items():
            a_, b_ = W.hm(a), W.hm(b)
            win = dm[(s[dm] >= a_) & (s[dm] + W.WIN <= b_)]
            win = win[np.argsort(s[win])]
            for key, idx in (("window slide", win), ("window 10min", win[::W.L])):
                feats[key].append(np.c_[lsd[idx], wmean[idx] - base, prev[idx]])
                rows[key] += [(day, W.week_of(day), p, int(s[i])) for i in idx]
            smp = dm[(s[dm] >= a_) & (s[dm] < b_)]
            smp = smp[np.argsort(s[smp])]
            feats["raw sample"].append(Rf[smp])
            rows["raw sample"] += [(day, W.week_of(day), p, int(s[i])) for i in smp]
    out = {}
    n = len(links)
    for key in ("window slide", "window 10min", "raw sample"):
        meta = pd.DataFrame(rows[key], columns=["day", "week", "period", "sec"])
        F = np.vstack(feats[key]).astype(np.float32)
        if key == "raw sample":
            out[key] = (meta, F)
        else:
            out[key + " 3"] = (meta, F)
            out[key + " 2"] = (meta, F[:, :2 * n])
    return out


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    data = build(J, X, links)
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    rows = []
    for var in VARIANTS:
        meta, F = data[var]
        pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
        Y = {r: Yp[r][pidx] for r in ROOMS}
        Ylab = np.c_[[Y[r] for r in ROOMS]].T
        per = meta.period.values
        N(f"{var}: {len(meta)} rows x {F.shape[1]} values; missing {pct(np.isnan(F).mean())}")
        for (train, test), pj in zip(PATS, PAT_JA):
            trm, tem = meta.week.isin(train).values, (meta.week == test).values
            Pm = T77.deep_probs("mlp", F, None, Ylab, trm, tem)
            for j, room in enumerate(ROOMS):
                y = Y[room]
                tr = trm & (y >= 0)
                ok = y[tem] >= 0
                if not tr.any() or not ok.any():
                    continue
                yt = y[tem][ok]
                share = {q: (Yp[room][(pmeta.week.isin(train)).values & (pmeta.period == q).values] == 1).mean()
                         for q in range(1, 7)}
                prob = {"usual": np.array([share[q] for q in per[tem]])}
                for k in MODELS:
                    prob[k] = Pm[:, j] if k == "mlp" else T77.tab_prob(k, F[tr], y[tr], F[tem])
                for k, p in prob.items():
                    rows.append(dict(variant=var, pattern=pj, train="+".join(train), test=test, room=room, model=k,
                                     n=int(ok.sum()), right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                     within_auc=within_auc(yt, p[ok], per[tem][ok])))
            N(f"  {var} {pj} done")
            pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t95_per_window.csv"), index=False, float_format="%.4f")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t95_per_window.csv"), index=False, float_format="%.4f")
    summary(R)
    figure(R)
    N.save()


def summary(R):
    for var in VARIANTS:
        for k in ["usual"] + MODELS:
            vals = []
            for pj in PAT_JA:
                z = R[(R.variant == var) & (R.pattern == pj) & (R.model == k)]
                vals.append(f"{pj} {pct(z.right.sum() / z.n.sum())} AUC {z.within_auc.mean():.3f}")
            N(f"[{var}] {k}: " + ", ".join(vals))


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t95_per_window.csv"), dtype={"room": str})
    fig, ax = plt.subplots(1, 5, figsize=(26, 5.6), sharey=True)
    cols = {"usual": "#ffffff", "logistic": "#9aa4b1", "tree": "#c9c9c9", "rf": "#3f8f4f", "xgb": "#6f9fd8", "lgbm": "#2f6db3", "mlp": "#d0632b"}
    for a_, var in zip(ax, VARIANTS):
        xs = np.arange(len(PAT_JA))
        ks = ["usual"] + MODELS
        wb = 0.8 / len(ks)
        for j, k in enumerate(ks):
            v = []
            for pj in PAT_JA:
                z = R[(R.variant == var) & (R.pattern == pj) & (R.model == k)]
                v.append(z.right.sum() / z.n.sum())
            a_.bar(xs + (j - (len(ks) - 1) / 2) * wb, v, wb, color=cols[k], edgecolor="#555555" if k == "usual" else "none",
                   hatch="//" if k == "usual" else None, lw=0.8, label=T77.NAME[k])
        a_.set_xticks(xs); a_.set_xticklabels(["①1・2→3", "②1・3→2", "③2・3→1", "④1→2", "⑤1→3"], fontsize=9)
        a_.set_ylim(0.5, 0.9)
        a_.set_yticks(np.arange(0.5, 0.91, 0.05)); a_.set_yticklabels([f"{int(round(100 * t_))}" for t_ in np.arange(0.5, 0.91, 0.05)])
        a_.set_title(VAR_JA[var], fontsize=10.5, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].set_ylabel("正解率（%）")
    ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    fig.suptitle("まとめずに1つの窓・1つのサンプルごとに答えたときの正解率（12部屋、パターンごと）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_per_window")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
