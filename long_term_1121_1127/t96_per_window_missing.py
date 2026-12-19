"""
t96: the answers every 36 s of t95 with the other ways to treat missing samples, so that both forms (per period and
per 36 s) have the same missing-value patterns.
  raw, one 36-s sample (148 values):
    -105      a missing sample = -105 dBm
    previous  the last value received (t95)
    none      left missing (NaN): decision tree, random forest, XGBoost, LightGBM only
  processed, sliding 10-min windows, 3 values per link (揺れ, 強さの変化, 直前の10分の揺れ = 444):
    current   SD from the samples received (>= 5 of 17), a missing window value = training median (t95)
    previous  every missing sample set to the last value received first, then SD, T, the three values
    -105      every missing sample set to -105 dBm first, then the same
    nan       as current but the missing window values left missing: tree models only
Patterns ① w1+w2 -> w3, ② w1+w3 -> w2, ③ w2+w3 -> w1, ④ w1 -> w2, ⑤ w1 -> w3, never pooled; models and settings as t95.

Output t96_per_window_missing.csv, t96_per_window_missing_numbers.txt
"""
import os
import warnings

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W
import t70_room_all_links as T70
import t77_room01_models as T77
import t82_raw_missing as T82
import t95_per_window as T95

warnings.filterwarnings("ignore")
mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t96_per_window_missing_numbers.txt"))
ROOMS = T70.ROOMS
MODELS = T95.MODELS
NAN_MODELS = ["tree", "rf", "xgb", "lgbm"]
WEEKEND = W.WEEKEND


def pct(x):
    return f"{100 * x:.2f} %"


def windows(J, Xf, Xraw):
    """sliding windows inside periods; SD, T and the three values from the table Xf (filled or not)"""
    d, s = J["d"], J["sec"]
    V = mlfeat.roll(Xf, W.L, W.MIN_VALID).std().clip(lower=W.FLOOR_DB).values
    ref = np.isin(d, WEEKEND) & (s >= W.hm("09:00")) & (s + W.WIN < W.hm("18:40"))
    T = np.nanpercentile(V[ref], W.Q, axis=0)
    lsd = np.log(np.maximum(V, 1e-3) / T[None, :])
    lsd[~np.isfinite(V)] = np.nan
    wmean = mlfeat.roll(Xf, W.L, W.MIN_VALID).mean().values
    prev = np.full_like(lsd, np.nan)
    prev[W.L - 1:] = lsd[:-(W.L - 1)]
    R = Xf.values.astype(float)
    rows, feats = [], []
    for day in W.CLASS_DAYS:
        dm = np.where(d == day)[0]
        early = dm[(s[dm] >= W.hm("07:00")) & (s[dm] < W.hm("08:30"))]
        base = np.nanmedian(R[early], 0)
        for p, (a, b) in W.PERIODS.items():
            win = dm[(s[dm] >= W.hm(a)) & (s[dm] + W.WIN <= W.hm(b))]
            win = win[np.argsort(s[win])]
            feats.append(np.c_[lsd[win], wmean[win] - base, prev[win]])
            rows += [(day, W.week_of(day), p, int(s[i])) for i in win]
    return pd.DataFrame(rows, columns=["day", "week", "period", "sec"]), np.vstack(feats).astype(np.float32), T


def samples(J, Xf):
    d, s = J["d"], J["sec"]
    R = Xf.values.astype(np.float32)
    rows, feats = [], []
    for day in W.CLASS_DAYS:
        dm = np.where(d == day)[0]
        for p, (a, b) in W.PERIODS.items():
            smp = dm[(s[dm] >= W.hm(a)) & (s[dm] < W.hm(b))]
            smp = smp[np.argsort(s[smp])]
            feats.append(R[smp])
            rows += [(day, W.week_of(day), p, int(s[i])) for i in smp]
    return pd.DataFrame(rows, columns=["day", "week", "period", "sec"]), np.vstack(feats)


def run(name, meta, F, Yp, pmeta, key_p, models, nan_mode, rows):
    pidx = np.array([key_p[(d_, p_)] for d_, p_ in zip(meta.day, meta.period)])
    Y = {r: Yp[r][pidx] for r in ROOMS}
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    per = meta.period.values
    for (train, test), pj in zip(T95.PATS, T95.PAT_JA):
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        Pm = T77.deep_probs("mlp", F, None, Ylab, trm, tem) if "mlp" in models else None
        for j, room in enumerate(ROOMS):
            y = Y[room]
            tr = trm & (y >= 0)
            ok = y[tem] >= 0
            if not tr.any() or not ok.any():
                continue
            yt = y[tem][ok]
            share = {q: (Yp[room][(pmeta.week.isin(train)).values & (pmeta.period == q).values] == 1).mean() for q in range(1, 7)}
            prob = {"usual": np.array([share[q] for q in per[tem]])}
            for k in models:
                if k == "mlp":
                    prob[k] = Pm[:, j]
                elif nan_mode:
                    prob[k] = T82.nan_prob(k, F[tr], y[tr], F[tem])
                else:
                    prob[k] = T77.tab_prob(k, F[tr], y[tr], F[tem])
            for k, p in prob.items():
                rows.append(dict(variant=name, pattern=pj, train="+".join(train), test=test, room=room, model=k,
                                 n=int(ok.sum()), right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                 within_auc=T95.within_auc(yt, p[ok], per[tem][ok])))
        N(f"  {name} {pj} done")
        pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t96_per_window_missing.csv"), index=False, float_format="%.4f")


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    X0 = X[links].astype(float)
    pmeta = pd.DataFrame([(d_, p_) for d_ in W.CLASS_DAYS for p_ in W.PERIODS], columns=["day", "period"])
    pmeta["week"] = pmeta.day.map(W.week_of)
    Yp = T70.labels(S, pmeta)
    key_p = {(r.day, r.period): i for i, r in enumerate(pmeta.itertuples())}
    rows = []
    # raw samples: -105 and NaN
    meta, F = samples(J, X0.fillna(-105.0))
    N(f"raw -105: {F.shape}")
    run("raw -105", meta, F, Yp, pmeta, key_p, MODELS, False, rows)
    meta, F = samples(J, X0)
    N(f"raw none: {F.shape}, missing {pct(np.isnan(F).mean())}")
    run("raw none", meta, F, Yp, pmeta, key_p, NAN_MODELS, True, rows)
    # windows: previous, -105, nan
    for name, Xf in (("window previous", X0.ffill().fillna(-105.0)), ("window -105", X0.fillna(-105.0))):
        meta, F, T = windows(J, Xf, X0)
        N(f"{name}: {F.shape}, T median {np.nanmedian(T):.3f}, missing {pct(np.isnan(F).mean())}")
        run(name, meta, F, Yp, pmeta, key_p, MODELS, False, rows)
    meta, F, T = windows(J, X0, X0)
    N(f"window nan: {F.shape}, missing {pct(np.isnan(F).mean())}")
    run("window nan", meta, F, Yp, pmeta, key_p, NAN_MODELS, True, rows)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t96_per_window_missing.csv"), index=False, float_format="%.4f")
    for var in R.variant.unique():
        for k in ["usual"] + MODELS:
            z0 = R[(R.variant == var) & (R.model == k)]
            if not len(z0):
                continue
            N(f"[{var}] {k}: " + ", ".join(
                f"{pj} {pct(z0[z0.pattern == pj].right.sum() / z0[z0.pattern == pj].n.sum())} AUC {z0[z0.pattern == pj].within_auc.mean():.3f}"
                for pj in T95.PAT_JA))
    N.save()


if __name__ == "__main__":
    main()
