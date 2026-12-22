"""
t108: the threshold T of the processed input taken from the weekends of the TRAINING weeks only, so that no data of
the test week is used for T (until t107 one T per link came from all six weekend days, the test week's weekend
included).

  pattern  training weeks  weekend days for T
  ①        w1 + w2         11/21, 11/22, 11/28, 11/29 (4 days)
  ②        w1 + w3         11/21, 11/22, 12/5, 12/6
  ③        w2 + w3         11/28, 11/29, 12/5, 12/6
  ④ ⑤      w1              11/21, 11/22 (2 days)

T = 99th percentile of the window SD over the windows of those days inside 9:00-18:40 (same rule as before).
Everything else as t95 / t96: sliding windows of 17 samples moved by one sample (one answer every 36 s), 3 values per
link for the 148 links (444), the same models and settings, patterns never pooled. Missing-value treatments:
  received   SD from the samples received (>= 5 of 17); a missing window value = training median (t95 "window slide 3")
  previous   every missing sample = the last value received, then SD, T, the three values (t96)
  -105       every missing sample = -105 dBm, then the same (t96)
  nan        as received, missing window values left missing: tree models only (t96)

揺れ = ln(SD / T) = ln SD - ln T, so a different T only shifts each link's column by a constant: models that standardise
their inputs (logistic regression, MLP) and tree models (splits on order) should give the same answers. This script
checks that by running everything again and comparing with t95 / t96.

Output t108_T_train_weekends.csv, t108_T_train_weekends_numbers.txt
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t77_room01_models as T77
import t82_raw_missing as T82
import t95_per_window as T95
import t96_per_window_missing as T96

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t108_T_train_weekends_numbers.txt"))
OUT = os.path.join(W.HERE, "t108_T_train_weekends.csv")
ROOMS = T70.ROOMS
MODELS = T95.MODELS
NAN_MODELS = T96.NAN_MODELS


def pct(x):
    return f"{100 * x:.2f} %"


def train_weekend(train):
    return [d_ for d_ in W.WEEKEND if W.week_of(d_) in train]


def T_received(J, cols, days):
    """T as in three_weeks.judge, from the given weekend days only"""
    lo, hi = mlfeat.covered(J["sec"], W.L)
    ref = np.isin(J["d"], days) & (lo >= W.hm("09:00")) & (hi < W.hm("18:40"))
    return np.nanpercentile(J["v"][:, cols][ref].astype(float), W.Q, axis=0)


def fit_score(name, pj, train, test, meta, F, Yp, pmeta, key_p, models, nan_mode, rows):
    pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
    Y = {r: Yp[r][pidx] for r in ROOMS}
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    per = meta.period.values
    trm, tem = meta.week.isin(train).values, (meta.week == test).values
    Pm = T77.deep_probs("mlp", F, None, Ylab, trm, tem) if "mlp" in models else None
    for j, room in enumerate(ROOMS):
        y = Y[room]
        tr = trm & (y >= 0)
        ok = y[tem] >= 0
        if not tr.any() or not ok.any():
            continue
        yt = y[tem][ok]
        for k in models:
            if k == "mlp":
                p = Pm[:, j]
            elif nan_mode:
                p = T82.nan_prob(k, F[tr], y[tr], F[tem])
            else:
                p = T77.tab_prob(k, F[tr], y[tr], F[tem])
            rows.append(dict(variant=name, pattern=pj, train="+".join(train), test=test, room=room, model=k,
                             n=int(ok.sum()), right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                             within_auc=T95.within_auc(yt, p[ok], per[tem][ok])))
    pd.DataFrame(rows).to_csv(OUT, index=False, float_format="%.4f")


def main(only=None):
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    cols = [list(J["links"]).index(l) for l in links]
    X0 = X[links].astype(float)
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    ex = links.index("9-8")
    rows = []
    for (train, test), pj in zip(T95.PATS, T95.PAT_JA):
        if only and pj not in only:
            continue
        days = train_weekend(train)
        N(f"{pj} train {'+'.join(train)} -> {test}: weekend days for T {days}")
        # received only: J with T from the training weekends
        Jp = dict(J)
        Tfull = J["T"].astype(float).copy()
        Tp = T_received(J, cols, days)
        Tfull[cols] = Tp
        Jp["T"] = Tfull
        N(f"  received: T of link 9-8 {Tp[ex]:.3f} dB (six days {float(J['T'][cols][ex]):.3f}); "
          f"median over the 148 links {np.median(Tp):.3f} (six days {np.median(J['T'][cols]):.3f})")
        meta, F = T95.build(Jp, X, links)["window slide 3"]
        fit_score("received", pj, train, test, meta, F, Yp, pmeta, key_p, MODELS, False, rows)
        # previous, -105, nan: t96.windows reads its module-level WEEKEND for T
        T96.WEEKEND = days
        for name, Xf, ms, nanm in (("previous", X0.ffill().fillna(-105.0), MODELS, False),
                                   ("-105", X0.fillna(-105.0), MODELS, False),
                                   ("nan", X0, NAN_MODELS, True)):
            meta, F, T = T96.windows(J, Xf, X0)
            N(f"  {name}: T of link 9-8 {T[ex]:.3f} dB, median {np.nanmedian(T):.3f}")
            fit_score(name, pj, train, test, meta, F, Yp, pmeta, key_p, ms, nanm, rows)
        T96.WEEKEND = W.WEEKEND
        N(f"  {pj} done")
        N.save()
    compare()
    N.save()


def compare():
    R = pd.read_csv(OUT, keep_default_na=False, na_values=[""])
    old95 = pd.read_csv(os.path.join(W.HERE, "t95_per_window.csv"))
    old95 = old95[old95.variant == "window slide 3"].assign(variant="received")
    old96 = pd.read_csv(os.path.join(W.HERE, "t96_per_window_missing.csv"))
    old96 = old96[old96.variant.str.startswith("window")].copy()
    old96["variant"] = old96.variant.str.replace("window ", "", regex=False)
    old = pd.concat([old95, old96], ignore_index=True)
    N("accuracy with T from the training weekends (in brackets: T from all six weekend days, t95 / t96)")
    for var in ["received", "previous", "-105", "nan"]:
        for k in MODELS:
            z = R[(R.variant == var) & (R.model == k)]
            if not len(z):
                continue
            parts = []
            for pj in T95.PAT_JA:
                a = z[z.pattern == pj]
                b = old[(old.variant == var) & (old.model == k) & (old.pattern == pj)]
                if not len(a):
                    continue
                parts.append(f"{pj} {pct(a.right.sum() / a.n.sum())} ({pct(b.right.sum() / b.n.sum()) if len(b) else '-'})")
            N(f"  [{var}] {k}: " + ", ".join(parts))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
