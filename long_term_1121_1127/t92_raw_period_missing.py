"""
t92: raw input of the period only (t91: the 36-s RSSI of the 148 links from the start to the end of the period, 166
samples, no 10 min before) with the three ways to treat missing samples of t82:
  -105      set to -105 dBm (weaker than any value received)
  previous  the last value received on that link (past only)  -> results of t91
  none      left missing (NaN): decision tree, random forest, XGBoost, LightGBM only
Same tests (all five), models and settings as t77/t82. Also the t82 results (10 min before + the period) side by side.

Output fig_raw_period_missing (.png/.pdf), t92_raw_period_missing_numbers.txt, t92_raw_period_missing.csv
"""
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
import t82_raw_missing as T82
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t92_raw_period_missing_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
MODELS = T77.TAB + T77.DEEP
NAN_MODELS = ["tree", "rf", "xgb", "lgbm"]
FILLS = ["-105", "previous", "none"]
FILL_JA = {"-105": "−105 dBm で埋める", "previous": "直前の値で埋める", "none": "埋めない（NaN、木のモデルだけ）"}


def pct(x):
    return f"{100 * x:.2f} %"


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
    T82.PAD, T82.STEPS = 0, 6000 // 36
    T77.STEPS = T82.STEPS
    base = T82.sequences(J, raw.values, meta)
    seqs = {"-105": np.where(np.isnan(base), -105.0, base).astype(np.float32), "none": base}
    N(f"input {base.shape} (the period only); missing {pct(np.isnan(base).mean())}")
    rows = []
    for fill in ("-105", "none"):
        Seq = seqs[fill]
        flat = Seq.reshape(len(meta), -1)
        models = NAN_MODELS if fill == "none" else MODELS
        for train, test in SCHEMES:
            trm, tem = meta.week.isin(train).values, (meta.week == test).values
            P = {k: T77.deep_probs(k, flat, Seq, Ylab, trm, tem) for k in T77.DEEP if k in models}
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
                        prob[k] = T82.nan_prob(k, flat[tr], y[tr], flat[tem])
                    else:
                        prob[k] = T77.tab_prob(k, flat[tr], y[tr], flat[tem])
                for k, p in prob.items():
                    rows.append(dict(fill=fill, train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                     right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                     within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
            N(f"  {fill}: {'+'.join(train)} -> {test} done")
            pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t92_raw_period_missing.csv"), index=False, float_format="%.4f")
    R = pd.DataFrame(rows)
    prev = pd.read_csv(os.path.join(W.HERE, "t91_raw_no_before.csv"), dtype={"room": str}).assign(fill="previous")
    R = pd.concat([R, prev], ignore_index=True)
    R.to_csv(os.path.join(W.HERE, "t92_raw_period_missing.csv"), index=False, float_format="%.4f")
    Q = pd.read_csv(os.path.join(W.HERE, "t82_raw_missing.csv"), dtype={"room": str})
    for sch, two in (("two weeks", True), ("one week", False)):
        for grp in ("all 12 rooms", "node rooms", "other rooms"):
            def pick(D):
                D = D[D.train.str.contains(r"\+") == two]
                return D[D.room.isin(NODE_ROOMS)] if grp == "node rooms" else (D[~D.room.isin(NODE_ROOMS)] if grp == "other rooms" else D)
            a, b = pick(R), pick(Q)
            for fill in FILLS:
                ks = ["usual"] + (NAN_MODELS if fill == "none" else MODELS)
                N(f"[{sch}] {grp}: {fill}: " + ", ".join(
                    f"{k} {pct(a[(a.fill == fill) & (a.model == k)].right.sum() / a[(a.fill == fill) & (a.model == k)].n.sum())} "
                    f"(with 10 min before {pct(b[(b.fill == fill) & (b.model == k)].right.sum() / b[(b.fill == fill) & (b.model == k)].n.sum())})"
                    for k in ks))
    figure()
    N.save()


def figure():
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    R = pd.read_csv(os.path.join(W.HERE, "t92_raw_period_missing.csv"), dtype={"room": str})
    R = R[R.train.str.contains(r"\+")]
    z = R[(R.model == "usual") & (R.fill == "previous")]
    base = z.right.sum() / z.n.sum()
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.6))
    cols = {"-105": "#9aa4b1", "previous": "#2f6db3", "none": "#3f8f4f"}
    for a_, (m, ttl, lo, hi) in zip(ax, (("acc", "0/1 の正解率（%）", 0.55, 0.85), ("auc", "同じ時限どうしの AUC", 0.45, 0.72))):
        xs = np.arange(len(MODELS))
        for j, fill in enumerate(FILLS):
            v = []
            for k in MODELS:
                zz = R[(R.fill == fill) & (R.model == k)]
                v.append(np.nan if not len(zz) else (zz.right.sum() / zz.n.sum() if m == "acc" else zz.within_auc.mean()))
            pos = xs + (j - 1) * 0.27
            a_.bar(pos, v, 0.27, color=cols[fill], label=FILL_JA[fill])
            for p_, v_ in zip(pos, v):
                if np.isfinite(v_):
                    a_.text(p_, v_ + 0.003, f"{100 * v_:.0f}" if m == "acc" else f"{v_:.2f}", ha="center", fontsize=7.5)
        ref = base if m == "acc" else 0.5
        a_.axhline(ref, color="#111111", lw=1.1, ls="--")
        a_.text(len(MODELS) - 0.5, ref + 0.003, f"電波なし {100 * ref:.0f}" if m == "acc" else "見分けられない 0.50", ha="right", fontsize=9)
        a_.set_xticks(xs); a_.set_xticklabels([T77.NAME[k].replace("DL：", "DL\n") for k in MODELS], fontsize=9)
        a_.set_ylim(lo, hi)
        ticks = np.arange(lo, hi + 0.001, 0.05)
        a_.set_yticks(ticks); a_.set_yticklabels([f"{int(round(100 * t_))}" if m == "acc" else f"{t_:.2f}" for t_ in ticks])
        a_.set_title(f"{ttl}、12部屋（2週で学習、3テスト）", fontsize=11, loc="left")
        a_.legend(frameon=False, fontsize=9, loc="upper left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("生データだけ・時限の中だけ（10分前なし）：欠けたサンプルの扱い", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_raw_period_missing")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
