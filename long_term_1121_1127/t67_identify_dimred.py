"""
t67: weekday periods only. Does learning on two weeks help, and does reducing the dimensions help, to tell which weekday
and period (30 classes) a period of another week is? RSSI sheet only, the 148 links usable in all three weeks; weekend
days are not used (they only set T).

Examples: windows (17 samples, moved by one) lying wholly inside a period of a class day; label weekday x period.
A period of the test week is given the class with the largest sum of log probabilities over its windows.
Training -> test: week 1 -> weeks 2, 3 (as t66); weeks 1+2 -> 3; weeks 1+3 -> 2; weeks 2+3 -> 1.
Features: F0 log(SD/T) of the 148 links, F1 mean log(SD/T) per node (18) (t66).
Reduction (fitted on the training weeks only): none; PCA to 3, 5, 10, 20, 40 dimensions; the k features with the
largest ANOVA F between the 30 classes (k = 5, 10, 20, 40); every one followed by linear discriminant analysis
(shrinkage) or logistic regression (C = 0.05).
Choosing fairly: with two training weeks, the setting is chosen by training on one of them and scoring on the other
(both ways), then refitted on both and scored once on the test week. With one training week there is no second week to
choose with, so the whole table is shown (the best value of the table is optimistic).

Output fig_identify_dimred (.png/.pdf), t67_dimred_numbers.txt, t67_dimred_table.csv
"""
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import t66_identify_periods as T66
from common import save

N = W.Notes(os.path.join(W.HERE, "t67_dimred_numbers.txt"))
REDS = [("none", None)] + [("pca", k) for k in (3, 5, 10, 20, 40)] + [("anova", k) for k in (5, 10, 20, 40)]
MODELS = ["lda", "lr"]
SCHEMES = [(("w1",), "w2"), (("w1",), "w3"), (("w1", "w2"), "w3"), (("w1", "w3"), "w2"), (("w2", "w3"), "w1")]


def pct(x):
    return f"{100 * x:.2f} %"


def pipe(red, k, model, ndim):
    steps = [StandardScaler()]
    if red == "pca":
        steps.append(PCA(n_components=min(k, ndim), random_state=0))
    elif red == "anova":
        steps.append(SelectKBest(f_classif, k=min(k, ndim)))
    steps.append(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto") if model == "lda"
                 else LogisticRegression(max_iter=3000, C=0.05))
    return make_pipeline(*steps)


def run(A, slot, keys, wk, lab, train, test, red, k, model):
    tr = (slot >= 0) & np.isin(wk, train)
    med = np.nanmedian(A[tr], 0)
    good = np.isfinite(med)
    X = np.where(np.isfinite(A), A, med[None, :])[:, good]
    clf = pipe(red, k, model, X.shape[1]).fit(X[tr], lab[tr])
    cl = list(clf.classes_)
    exact = top3 = per = wdk = 0
    n = 0
    for s_, (day, w, wd, p) in enumerate(keys):
        if w != test:
            continue
        o = np.argsort(-clf.predict_log_proba(X[slot == s_]).sum(0))
        pred = cl[o[0]]
        exact += pred == f"{wd}{p}"
        top3 += f"{wd}{p}" in [cl[i] for i in o[:3]]
        per += int(pred[1]) == p
        wdk += pred[0] == wd
        n += 1
    return dict(exact=exact / n, top3=top3 / n, period=per / n, weekday=wdk / n)


def main():
    J = W.judgement()
    t, X = W.data()
    F = T66.build(J, X)
    slot, keys = T66.slots(J)
    wk = np.array([keys[k][1] if k >= 0 else "" for k in slot])
    lab = np.array([f"{keys[k][2]}{keys[k][3]}" if k >= 0 else "" for k in slot])
    N("[setup] 30 classes (weekday x period); chance: exact 3.33 %, top 3 10.00 %, period 16.67 %, weekday 20.00 %")
    rows = []
    for fs in ("F0", "F1"):
        for (train, test) in SCHEMES:
            for (red, k), model in itertools.product(REDS, MODELS):
                if fs == "F1" and k and k > 18:
                    continue
                r = run(F[fs], slot, keys, wk, lab, list(train), test, red, k, model)
                rows.append(dict(features=fs, train="+".join(train), test=test, reduction=red, k=k or 0, model=model, **r))
        print(fs, "done")
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(W.HERE, "t67_dimred_table.csv"), index=False, float_format="%.4f")
    # one training week: the whole table (optimistic if the best is picked)
    for fs in ("F0", "F1"):
        for test in ("w2", "w3"):
            x = T[(T.features == fs) & (T.train == "w1") & (T.test == test)].sort_values("exact", ascending=False)
            base = x[(x.reduction == "none") & (x.model == "lda")].iloc[0]
            N(f"[w1 -> {test}] {fs}: no reduction + LDA exact {pct(base.exact)}; best of the table {pct(x.exact.iloc[0])} "
              f"({x.reduction.iloc[0]} {int(x.k.iloc[0])} {x.model.iloc[0]}); median of the table {pct(x.exact.median())}")
    # two training weeks: choose the setting on the training weeks, then test once
    chosen = []
    for fs in ("F0", "F1"):
        for train, test in SCHEMES[2:]:
            a, b = train
            cand = T[(T.features == fs)][["reduction", "k", "model"]].drop_duplicates()
            best, best_v = None, -1
            for c in cand.itertuples():
                v = np.mean([run(F[fs], slot, keys, wk, lab, [x], y, c.reduction, c.k or None, c.model)["exact"]
                             for x, y in ((a, b), (b, a))])
                if v > best_v:
                    best, best_v = c, v
            r = T[(T.features == fs) & (T.train == "+".join(train)) & (T.test == test) & (T.reduction == best.reduction) &
                  (T.k == best.k) & (T.model == best.model)].iloc[0]
            base = T[(T.features == fs) & (T.train == "+".join(train)) & (T.test == test) & (T.reduction == "none") &
                     (T.model == "lda")].iloc[0]
            chosen.append(dict(features=fs, train="+".join(train), test=test, setting=f"{best.reduction} {int(best.k)} {best.model}",
                               valid=best_v, exact=r.exact, top3=r.top3, period=r.period, weekday=r.weekday, base_exact=base.exact))
            N(f"[{'+'.join(train)} -> {test}] {fs}: chosen on the training weeks {best.reduction} {int(best.k)} {best.model} "
              f"(between the training weeks {pct(best_v)}); test exact {pct(r.exact)}, top 3 {pct(r.top3)}, period {pct(r.period)}, "
              f"weekday {pct(r.weekday)}; no reduction + LDA exact {pct(base.exact)}")
    C = pd.DataFrame(chosen)
    for fs in ("F0", "F1"):
        x = C[C.features == fs]
        N(f"[two training weeks] {fs}: mean over the three tests exact {pct(x.exact.mean())} (no reduction {pct(x.base_exact.mean())}), "
          f"top 3 {pct(x.top3.mean())}, period {pct(x.period.mean())}, weekday {pct(x.weekday.mean())}")
    one = T[(T.train == "w1") & (T.reduction == "none") & (T.model == "lda")].groupby("features").exact.mean()
    N("[one training week] no reduction + LDA, mean of weeks 2 and 3: " + ", ".join(f"{k} {pct(v)}" for k, v in one.items()))
    figure(T, C)
    N.save()


def figure(T, C):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 3, figsize=(20, 5.6), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    for a_, fs, title in ((ax[0], "F0", "148リンクの SD/T を主成分分析で減らす"), (ax[1], "F1", "ノードごとの SD/T（18）を主成分分析で減らす")):
        for (tr, te), col, ls in (((("w1",), "w2"), "#d0632b", "--"), ((("w1",), "w3"), "#3f8f4f", "--"),
                                  ((("w1", "w2"), "w3"), "#3f8f4f", "-"), ((("w1", "w3"), "w2"), "#d0632b", "-"),
                                  ((("w2", "w3"), "w1"), "#2a6fb0", "-")):
            x = T[(T.features == fs) & (T.train == "+".join(tr)) & (T.test == te) & (T.model == "lda") & T.reduction.isin(["pca", "none"])]
            x = x.assign(kk=np.where(x.reduction == "none", 148 if fs == "F0" else 18, x.k)).sort_values("kk")
            ja = {"w1": "第1週", "w2": "第2週", "w3": "第3週"}
            a_.plot(x.kk, x.exact * 100, color=col, ls=ls, marker="o", ms=4, lw=1.6,
                    label=f"{'＋'.join(ja[w] for w in tr)}で学習→{ja[te]}")
        a_.axhline(100 / 30, color="#111111", lw=1.2, ls=":", label="偶然")
        a_.set_xscale("log")
        a_.minorticks_off()
        a_.set_xticks([3, 5, 10, 20, 40, 148] if fs == "F0" else [3, 5, 10, 18])
        a_.set_xticklabels([str(v) for v in ([3, 5, 10, 20, 40, "148（そのまま）"] if fs == "F0" else [3, 5, 10, "18（そのまま）"])])
        a_.set_xlabel("次元の数（主成分分析、判別分析で分類）")
        a_.set_ylabel("曜日・時限まで当たった割合（%）")
        a_.set_ylim(0, 50)
        a_.set_title(title, fontsize=12, loc="left")
        a_.legend(frameon=False, fontsize=8.5, loc="upper left")
    ja = {"w1": "第1週", "w2": "第2週", "w3": "第3週"}
    labels, v1, v2 = [], [], []
    for r in C[C.features == "F0"].itertuples():
        labels.append(f"{'＋'.join(ja[w] for w in r.train.split('+'))}\n→{ja[r.test]}")
        v1.append(r.base_exact * 100)
        v2.append(r.exact * 100)
    one = [T[(T.features == "F0") & (T.train == "w1") & (T.test == te) & (T.reduction == "none") & (T.model == "lda")].exact.iloc[0] * 100
           for te in ("w2", "w3")]
    labels = ["第1週\n→第2週", "第1週\n→第3週"] + labels
    v1 = one + v1
    v2 = [np.nan, np.nan] + v2
    xs = np.arange(len(labels))
    ax[2].bar(xs - 0.18, v1, 0.36, color="#9aa4b1", label="減らさない（148リンク・判別分析）")
    ax[2].bar(xs + 0.18, v2, 0.36, color="#7a3b9c", label="学習した週で選んだ減らし方")
    for xi, a, b in zip(xs, v1, v2):
        ax[2].text(xi - 0.18, a + 0.8, f"{a:.0f}", ha="center", fontsize=9)
        if np.isfinite(b):
            ax[2].text(xi + 0.18, b + 0.8, f"{b:.0f}", ha="center", fontsize=9)
    ax[2].axhline(100 / 30, color="#111111", lw=1.2, ls=":")
    ax[2].set_xticks(xs); ax[2].set_xticklabels(labels, fontsize=9)
    ax[2].set_ylim(0, 50)
    ax[2].set_ylabel("曜日・時限まで当たった割合（%）")
    ax[2].set_title("1週で学習と2週で学習", fontsize=12, loc="left")
    ax[2].legend(frameon=False, fontsize=8.5, loc="upper left")
    for a_ in ax:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s in zip(ax, "abc"):
        a_.text(-0.1, 1.04, f"({s})", transform=a_.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_identify_dimred")


if __name__ == "__main__":
    main()
