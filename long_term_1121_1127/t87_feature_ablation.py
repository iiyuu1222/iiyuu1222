"""
t87: are all three processed values needed? The 0/1 room answer with every subset of the three values of each link:
  sd   揺れ: mean log(SD/T) of the 10-min windows inside the period
  lev  強さの変化: mean RSSI of the period minus the 7:00-8:30 median of the same day
  brk  休み時間の揺れ: mean log(SD/T) of the windows over the break BEFORE the period
(no data from the future of the same day, one T for all weeks: t81 "past 100"), 148 links each.
Subsets: each alone (148 values), each pair (296), all three (444). Models: logistic regression, random forest, deep
learning MLP (settings as t77). All five tests; scores pooled over rooms and tests: 0/1 accuracy, within-period AUC.

Output fig_feature_ablation (.png/.pdf), t87_feature_ablation_numbers.txt, t87_feature_ablation.csv
"""
import itertools
import os
import warnings

import numpy as np
import pandas as pd

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
import t77_room01_models as T77
import t81_no_future as T81
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t87_feature_ablation_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
KINDS = ["sd", "lev", "brk"]
KIND_JA = {"sd": "揺れ", "lev": "強さの変化", "brk": "休み時間の揺れ"}
SUBSETS = [c for r in (1, 2, 3) for c in itertools.combinations(KINDS, r)]
MODELS = ["logistic", "rf", "mlp"]


def pct(x):
    return f"{100 * x:.2f} %"


def name(sub):
    return "＋".join(KIND_JA[k] for k in sub)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    cols = np.where(J["all"])[0]
    meta, F = T81.features(J, X[list(J["links"])].values.astype(float), cols, J["T"].astype(float), 100)
    n = len(cols)
    block = {"sd": list(range(n)), "lev": list(range(n, 2 * n)), "brk": list(range(2 * n, 3 * n))}
    Y = T70.labels(S, meta)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T
    per = meta.period.values
    rows = []
    for sub in SUBSETS:
        c = sum((block[k] for k in sub), [])
        Fs = F[:, c]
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
                    rows.append(dict(subset="+".join(sub), train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                     right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                     within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan))
        N(f"  {'+'.join(sub)} done")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t87_feature_ablation.csv"), index=False, float_format="%.4f")
    for sch, two in (("two weeks", True), ("one week", False)):
        for grp in ("all 12 rooms", "node rooms", "other rooms"):
            x = R[R.train.str.contains(r"\+") == two]
            x = x[x.room.isin(NODE_ROOMS)] if grp == "node rooms" else (x[~x.room.isin(NODE_ROOMS)] if grp == "other rooms" else x)
            for sub in SUBSETS:
                z = x[x.subset == "+".join(sub)]
                N(f"[{sch}] {grp}: {'+'.join(sub)}: " + ", ".join(
                    f"{k} {pct(z[z.model == k].right.sum() / z[z.model == k].n.sum())} AUC {z[z.model == k].within_auc.mean():.3f}"
                    for k in MODELS))
            z = x[x.model == "usual"]
            N(f"[{sch}] {grp}: no radio {pct(z.right.sum() / z.n.sum())}")
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t87_feature_ablation.csv"), dtype={"room": str})
    x = R[R.train.str.contains(r"\+")]
    base = x[(x.model == "usual") & (x.subset == "sd")]
    base = base.right.sum() / base.n.sum()
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.8))
    cols = {"logistic": "#9aa4b1", "rf": "#3f8f4f", "mlp": "#d0632b"}
    lab = {"logistic": "ロジスティック回帰", "rf": "ランダムフォレスト", "mlp": "DL：全結合（MLP）"}
    for a_, (m, ttl, lo, hi) in zip(ax, (("acc", "0/1 の正解率（%）", 0.7, 0.86), ("auc", "同じ時限どうしの AUC", 0.5, 0.76))):
        xs = np.arange(len(SUBSETS))
        for j, k in enumerate(MODELS):
            v = []
            for sub in SUBSETS:
                z = x[(x.subset == "+".join(sub)) & (x.model == k)]
                v.append(z.right.sum() / z.n.sum() if m == "acc" else z.within_auc.mean())
            pos = xs + (j - 1) * 0.27
            a_.bar(pos, v, 0.27, color=cols[k], label=lab[k])
            for p_, v_ in zip(pos, v):
                a_.text(p_, v_ + 0.002, f"{100 * v_:.1f}" if m == "acc" else f"{v_:.2f}", ha="center", fontsize=7.5)
        if m == "acc":
            a_.axhline(base, color="#111111", lw=1.1, ls="--")
            a_.text(len(SUBSETS) - 0.5, base + 0.002, f"電波なし {100 * base:.1f}", ha="right", fontsize=9)
        a_.set_xticks(xs); a_.set_xticklabels([name(s).replace("＋", "\n＋") for s in SUBSETS], fontsize=9)
        a_.set_ylim(lo, hi)
        ticks = np.arange(lo, hi + 0.001, 0.02)
        a_.set_yticks(ticks); a_.set_yticklabels([f"{int(round(100 * t_))}" if m == "acc" else f"{t_:.2f}" for t_ in ticks])
        a_.set_title(f"{ttl}、12部屋（2週で学習、3テスト）", fontsize=11, loc="left")
        a_.legend(frameon=False, fontsize=9, loc="upper left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("加工した3つの値は全部いるか（同じ日の未来は使わない）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_feature_ablation")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
