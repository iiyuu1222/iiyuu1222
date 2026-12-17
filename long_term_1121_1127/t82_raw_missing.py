"""
t82: raw values only (as t80), three ways to treat a sample with nothing received, and no data after the period.
Input of a period: the 36-s RSSI (dBm, as measured) of the 148 links from 10 min before the start to the END of the
period (183 samples; t80 also used the 10 min after the period, which is the future of the answer).
Missing samples (nothing received in 36 s, 5.8 % of the input):
  -105      set to -105 dBm (weaker than any value received, -102), as t80
  previous  the last value received before it on that link (only the past is used; the very first samples of the
            three weeks, before any value of the link, stay -105)
  none      left missing (NaN). Only models that take missing values can do this: decision tree and random forest
            (scikit-learn 1.9), XGBoost, LightGBM. Logistic regression, SVM and the neural networks cannot take NaN.
Same task, examples, tests (all five, agreed 2026-12-17), models and settings as t77/t80; the CNN and GRU are trained
on random 100-step crops of the 183 steps and answer with the mean over the crops.
Scores: 0/1 accuracy and within-period AUC (same period only).

Output fig_raw_missing (.png/.pdf), t82_raw_missing_numbers.txt, t82_raw_missing.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t82_raw_missing_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
PAD = 600
STEPS = (PAD + 6000) // 36          # 183 samples: 10 min before the start to the end of the period
FILLS = ["-105", "previous", "none"]
FILL_NAME = {"-105": "−105 dBm で埋める", "previous": "直前の値で埋める", "none": "埋めない（NaN のまま）"}
ALL_MODELS = ["logistic", "tree", "rf", "xgb", "lgbm", "svm", "mlp", "cnn", "gru"]
NAN_MODELS = ["tree", "rf", "xgb", "lgbm"]


def pct(x):
    return f"{100 * x:.2f} %"


def sequences(J, R, meta):
    d, s = J["d"], J["sec"]
    out = np.full((len(meta), R.shape[1], STEPS), np.nan, np.float32)
    for k, r in enumerate(meta.itertuples()):
        dm = np.where(d == r.day)[0]
        a = W.hm(W.PERIODS[r.period][0]) - PAD
        idx = dm[(s[dm] >= a) & (s[dm] < a + 36 * STEPS)]
        idx = idx[np.argsort(s[idx])]
        out[k, :, :len(idx)] = R[idx].T
    return out


def nan_prob(model, A, y, B):
    if len(set(y)) < 2:
        return np.full(len(B), float(y[0]))
    keep = ~np.all(np.isnan(A), 0)
    A, B = A[:, keep], B[:, keep]
    pos, neg = y.sum(), len(y) - y.sum()
    if model == "tree":
        m = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=0)
    elif model == "rf":
        m = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=4, random_state=0)
    elif model == "xgb":
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                          scale_pos_weight=neg / max(pos, 1), tree_method="hist", n_jobs=4, random_state=0, verbosity=0)
    else:
        m = LGBMClassifier(n_estimators=300, num_leaves=7, learning_rate=0.05, min_child_samples=5, colsample_bytree=0.5,
                           class_weight="balanced", random_state=0, verbose=-1, n_jobs=4)
    m.fit(A, y)
    return m.predict_proba(B)[:, 1]


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    links = list(J["links"][np.where(J["all"])[0]])
    raw = X[links].astype(float)
    meta, _, _ = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    per = meta.period.values
    base = sequences(J, raw.values, meta)
    prev = sequences(J, raw.ffill().fillna(-105.0).values, meta)
    seqs = {"-105": np.where(np.isnan(base), -105.0, base).astype(np.float32), "previous": prev, "none": base}
    N(f"periods {len(meta)}, input {base.shape} (10 min before the start to the end of the period); missing {pct(np.isnan(base).mean())}; "
      f"after filling with the previous value still missing {pct(np.isnan(prev).mean())}")
    gap = []
    R_ = raw.values
    for j in range(R_.shape[1]):
        m = np.isnan(R_[:, j])
        if m.any():
            runs = np.diff(np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])))[::2]
            gap.extend(runs.tolist())
    gap = np.array(gap)
    N(f"missing runs on the 148 links: {len(gap)} runs; one sample (36 s) {pct((gap == 1).mean())}, <= 5 samples (3 min) "
      f"{pct((gap <= 5).mean())}, > 100 samples (1 h) {pct((gap > 100).mean())}")
    T77.STEPS = STEPS
    rows = []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        for fill in FILLS:
            Seq = seqs[fill]
            flat = Seq.reshape(len(meta), -1)
            models = NAN_MODELS if fill == "none" else ALL_MODELS
            P = {k: T77.deep_probs(k, flat, Seq, Ylab, trm, tem) for k in ("mlp", "cnn", "gru") if k in models}
            for j, room in enumerate(ROOMS):
                y = Y[room]
                tr = trm & (y >= 0)
                ok = y[tem] >= 0
                if not tr.any() or not ok.any():
                    continue
                yt = y[tem][ok]
                prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean())}
                for k in models:
                    if k in P:
                        prob[k] = P[k][:, j]
                    elif fill == "none":
                        prob[k] = nan_prob(k, flat[tr], y[tr], flat[tem])
                    else:
                        prob[k] = T77.tab_prob(k, flat[tr], y[tr], flat[tem])
                for k, p in prob.items():
                    rows.append(dict(train="+".join(train), test=test, fill=fill, room=room, model=k, n=int(ok.sum()),
                                     right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                     within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
            N(f"  {'+'.join(train)} -> {test}: {fill} done")
            pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t82_raw_missing.csv"), index=False, float_format="%.4f")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t82_raw_missing.csv"), index=False, float_format="%.4f")
    for sch, m_ in (("two weeks", R.train.str.contains(r"\+")), ("one week", ~R.train.str.contains(r"\+"))):
        for grp, g in (("all 12 rooms", R.room.notna()), ("node rooms", R.room.isin(NODE_ROOMS)), ("other rooms", ~R.room.isin(NODE_ROOMS))):
            for fill in FILLS:
                x = R[m_ & g & (R.fill == fill)]
                N(f"[{sch}] {grp}: fill {fill}: " + ", ".join(
                    f"{k} {pct(x[x.model == k].right.sum() / x[x.model == k].n.sum())} AUC {x[x.model == k].within_auc.mean():.3f}"
                    for k in ["usual"] + (NAN_MODELS if fill == "none" else ALL_MODELS)))
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t82_raw_missing.csv"), dtype={"room": str})
    x = R[R.train.str.contains(r"\+")]
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.8))
    cols = {"-105": "#d0632b", "previous": "#2f6db3", "none": "#3f8f4f"}
    for a_, (metric, lab, lo, hi) in zip(ax, (("acc", "0/1 の正解率（%）、12部屋", 0.55, 0.9), ("auc", "同じ時限どうしの AUC、12部屋", 0.4, 0.75))):
        xs = np.arange(len(ALL_MODELS))
        for j, fill in enumerate(FILLS):
            v = []
            for k in ALL_MODELS:
                z = x[(x.fill == fill) & (x.model == k)]
                v.append(np.nan if not len(z) else (z.right.sum() / z.n.sum() if metric == "acc" else z.within_auc.mean()))
            pos = xs + (j - 1) * 0.27
            a_.bar(pos, v, 0.27, color=cols[fill], label=FILL_NAME[fill])
            for p_, v_ in zip(pos, v):
                if np.isfinite(v_):
                    a_.text(p_, v_ + 0.004, f"{100 * v_:.0f}" if metric == "acc" else f"{v_:.2f}", ha="center", fontsize=7.5)
        z = x[x.model == "usual"]
        b = z.right.sum() / z.n.sum() if metric == "acc" else 0.5
        a_.axhline(b, color="#111111", lw=1.1, ls="--")
        a_.text(len(ALL_MODELS) - 0.5, b + 0.004, f"電波なし {100 * b:.0f}" if metric == "acc" else "見分けられない 0.50", ha="right", fontsize=9)
        a_.set_xticks(xs); a_.set_xticklabels([T77.NAME[k].replace("DL：", "DL\n") for k in ALL_MODELS], fontsize=9)
        a_.set_ylim(lo, hi)
        ticks = np.arange(lo, hi + 0.001, 0.05)
        a_.set_yticks(ticks)
        a_.set_yticklabels([f"{int(round(100 * t_))}" if metric == "acc" else f"{t_:.2f}" for t_ in ticks])
        a_.set_title(lab, fontsize=11, loc="left")
        a_.legend(frameon=False, fontsize=9, loc="upper left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("生データだけ（時限の10分前〜時限の終わり）、欠けたサンプルの扱い方（2週で学習、3テスト）。「埋めない」は欠けた値をそのまま扱える木のモデルだけ",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_raw_missing")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
