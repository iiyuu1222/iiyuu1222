"""
t80: the 0/1 room answer of t77 trained on the RAW values only. No SD, no threshold T, no morning baseline, no break
values: the input of a period is the 36-s RSSI (dBm, as measured) of the 148 links from 10 min before to 10 min after
the period (200 samples). A sample with nothing received is set to -105 dBm (weaker than any value ever received, -102).
The only other step is the standardisation inside each model (per input, from the training weeks).

Same task, examples, training/test weeks, models and settings as t77:
  table models (one per room) on the 148 x 200 = 29,600 raw values laid out flat: logistic, tree, rf, xgb, lgbm, svm
  deep learning (one network for the 12 rooms): mlp on the same flat values; 1D CNN and GRU on the series
  (148 channels x 200 steps; trained on random 60-min crops, answered as the mean over 11 crops)
Scores as t77: 0/1 accuracy, within-period AUC, same-period same-floor pair test. Compared with t77 (the 444 values).

Output fig_raw_only (.png/.pdf), t80_raw_only_numbers.txt, t80_raw_only.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t80_raw_only_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
TAB, DEEP = T77.TAB, T77.DEEP
MODELS = ["usual"] + TAB + DEEP
NOT_RECEIVED = -105.0


def pct(x):
    return f"{100 * x:.2f} %"


def raw_sequences(J, X, meta):
    use = np.where(J["all"])[0]
    links = list(J["links"][use])
    raw = X[links].values.astype(np.float32)
    d, s = J["d"], J["sec"]
    out = np.full((len(meta), len(links), T77.STEPS), NOT_RECEIVED, np.float32)
    for k, r in enumerate(meta.itertuples()):
        dm = np.where(d == r.day)[0]
        a = W.hm(W.PERIODS[r.period][0]) - T77.PAD
        idx = dm[(s[dm] >= a) & (s[dm] < a + 36 * T77.STEPS)]
        idx = idx[np.argsort(s[idx])]
        out[k, :, :len(idx)] = raw[idx].T
    out[~np.isfinite(out)] = NOT_RECEIVED
    return out


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, _, _ = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    Seq = raw_sequences(J, X, meta)
    flat = Seq.reshape(len(meta), -1)
    N(f"periods {len(meta)}, raw array {Seq.shape} ({flat.shape[1]} values a period), not received {pct((Seq == NOT_RECEIVED).mean())}")
    per = meta.period.values
    rows = []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        P = {}
        for k in DEEP:
            P[k] = T77.deep_probs(k, flat, Seq, Ylab, trm, tem)
            N(f"  {'+'.join(train)} -> {test}: {k} done")
        for j, room in enumerate(ROOMS):
            y = Y[room]
            tr = trm & (y >= 0)
            ok = y[tem] >= 0
            if not tr.any() or not ok.any():
                continue
            yt = y[tem][ok]
            prob = {"usual": T72.share(y[tr], per[tr], per[tem], y[tr].mean())}
            for k in TAB:
                prob[k] = T77.tab_prob(k, flat[tr], y[tr], flat[tem])
            for k in DEEP:
                prob[k] = P[k][:, j]
            same_floor = [b for b in ROOMS if b != room and b[1] == room[1]]
            for k, p in prob.items():
                ps, npairs = T77.pair_share(p, y[tem], same_floor, Y, tem, per[tem])
                rows.append(dict(train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                 right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                 within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan,
                                 pair_share=ps, pair_n=npairs))
        N(f"{'+'.join(train)} -> {test} done")
        pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t80_raw_only.csv"), index=False, float_format="%.4f")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t80_raw_only.csv"), index=False, float_format="%.4f")
    summary(R)
    figure(R)
    N.save()


def summary(R):
    P77 = pd.read_csv(os.path.join(W.HERE, "t77_room01_models.csv"), dtype={"room": str})
    for sch in ("two weeks", "one week"):
        for grp in ("node rooms", "other rooms", "all 12 rooms"):
            for k in MODELS:
                out = []
                for name, D in (("raw", R), ("444 values (t77)", P77)):
                    x = D[D.train.str.contains(r"\+") == (sch == "two weeks")]
                    m = x.room.isin(NODE_ROOMS) if grp == "node rooms" else (~x.room.isin(NODE_ROOMS) if grp == "other rooms" else x.room.notna())
                    a = T77.agg(x[m & (x.model == k)])
                    out.append(f"{name}: right {pct(a['accuracy'])}, within-period AUC {a['within_auc']:.3f}, pair {pct(a['pair'])}")
                N(f"[{sch}] {grp}: {k}: " + " | ".join(out))


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t80_raw_only.csv"), dtype={"room": str})
    P77 = pd.read_csv(os.path.join(W.HERE, "t77_room01_models.csv"), dtype={"room": str})
    models = [k for k in MODELS if k != "usual"]
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.8))
    for a_, (metric, title, lo, hi) in zip(ax, (("accuracy", "0/1 の正解率（%）、12部屋", 0.6, 0.9),
                                                ("within_auc", "同じ時限どうしの AUC（時間帯の助けなし）、12部屋", 0.4, 0.8))):
        xs = np.arange(len(models))
        for j, (name, D, col) in enumerate((("生データだけ", R, "#d0632b"), ("加工した444個の値（t77）", P77, "#9aa4b1"))):
            x = D[D.train.str.contains(r"\+")]
            v = [T77.agg(x[x.model == k])[metric] for k in models]
            pos = xs + (j - 0.5) * 0.38
            a_.bar(pos, v, 0.38, color=col, label=name)
            for p_, v_ in zip(pos, v):
                a_.text(p_, v_ + 0.004, f"{100 * v_:.0f}" if metric == "accuracy" else f"{v_:.2f}", ha="center", fontsize=8)
        x = R[R.train.str.contains(r"\+")]
        base = T77.agg(x[x.model == "usual"])[metric]
        a_.axhline(base, color="#111111", lw=1.2, ls="--")
        a_.text(len(models) - 0.5, base + 0.004, f"電波なし {100 * base:.0f}" if metric == "accuracy" else f"見分けられない {base:.2f}",
                ha="right", fontsize=9)
        a_.set_xticks(xs); a_.set_xticklabels([T77.NAME[k].replace("DL：", "DL\n") for k in models], fontsize=9)
        a_.set_ylim(lo, hi)
        ticks = np.arange(lo, hi + 0.001, 0.05)
        a_.set_yticks(ticks)
        a_.set_yticklabels([f"{int(round(100 * t_))}" if metric == "accuracy" else f"{t_:.2f}" for t_ in ticks])
        a_.set_title(title, fontsize=11, loc="left")
        a_.legend(frameon=False, fontsize=9, loc="upper right")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("生データだけで学習（2週で学習、3テストの合計）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_raw_only")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
