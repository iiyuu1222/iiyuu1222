"""
t69: the usual five models - decision tree, random forest, XGBoost, LightGBM, SVM - on the weekday-period task, plus
linear discriminant analysis (LDA, what t66-t68 used) as the reference. RSSI sheet only, weekdays only (weekend days
only set T), the 148 links usable in all three weeks.

Task P (何限か / 曜日×時限か): one example = one window (17 samples, moved by one) lying wholly inside a period of a
class day. Two targets, each with its own model:
  period   1-6 (6 classes, chance 16.67 %)
  slot     weekday x period (30 classes, chance 3.33 %)
A period of the test week gets the class with the largest MEAN probability over its windows (the same rule for every
model; trees give probabilities of exactly 0, so sums of logs are not used here).
Training -> test: week 1 -> weeks 2 and 3; weeks 1+2 -> 3, 1+3 -> 2, 2+3 -> 1 (leave one week out).
Features: F1 mean log(SD/T) per node (18), and F0 log(SD/T) of the 148 links (t66).

Task C (授業があるか): the period-level examples of t64 (rooms x class days x periods, class or no booking), the 6
features of t64; train on week 1, test on weeks 2 and 3; AUC on the 3 rooms with a node inside and on all rooms.

Settings are fixed beforehand (not tuned on any test week):
  decision tree  max_depth 8, min_samples_leaf 20
  random forest  300 trees, min_samples_leaf 5
  XGBoost        300 trees, max_depth 4, learning rate 0.1, subsample 0.8, colsample 0.8
  LightGBM       300 trees, 15 leaves, learning rate 0.05, subsample 0.8, colsample 0.8, min_child_samples 20
  SVM            RBF kernel, C 1, gamma "scale", on standardised features, Platt probabilities
  LDA            shrinkage "auto", on standardised features
Output fig_five_models (.png/.pdf), t69_five_models_numbers.txt, t69_five_models_table.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import three_weeks as W
import t64_ml_weeks as T64
import t66_identify_periods as T66
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t69_five_models_numbers.txt"))
MODELS = ["tree", "rf", "xgb", "lgbm", "svm", "lda"]
NAME = {"tree": "決定木", "rf": "ランダムフォレスト", "xgb": "XGBoost", "lgbm": "LightGBM", "svm": "SVM", "lda": "判別分析（これまで）"}
SCHEMES = [(("w1",), "w2"), (("w1",), "w3"), (("w1", "w2"), "w3"), (("w1", "w3"), "w2"), (("w2", "w3"), "w1")]
SEED = 0


def pct(x):
    return f"{100 * x:.2f} %"


def make(model, binary=False):
    if model == "tree":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED)
    if model == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    if model == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", n_jobs=4, random_state=SEED, verbosity=0)
    if model == "lgbm":
        return LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, min_child_samples=20, random_state=SEED, verbose=-1, n_jobs=4)
    if model == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=SEED))
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def task_p(F, slot, keys):
    wk = np.array([keys[k][1] if k >= 0 else "" for k in slot])
    lab_slot = np.array([f"{keys[k][2]}{keys[k][3]}" if k >= 0 else "" for k in slot])
    lab_per = np.array([str(keys[k][3]) if k >= 0 else "" for k in slot])
    rows = []
    for fs in ("F1", "F0"):
        A = F[fs]
        for train, test in SCHEMES:
            tr = (slot >= 0) & np.isin(wk, train)
            med = np.nanmedian(A[tr], 0)
            good = np.isfinite(med)
            X = np.where(np.isfinite(A), A, med[None, :])[:, good]
            test_slots = [k for k, key in enumerate(keys) if key[1] == test]
            for target, lab in (("period", lab_per), ("slot", lab_slot)):
                le = LabelEncoder().fit(lab[tr])
                y = le.transform(lab[tr])
                for model in MODELS:
                    clf = make(model).fit(X[tr], y)
                    hit, hit_per, hit_wd = [], [], []
                    for k in test_slots:
                        day, w, wd, p = keys[k]
                        pr = clf.predict_proba(X[slot == k]).mean(0)
                        pred = le.inverse_transform([int(np.argmax(pr))])[0]
                        if target == "period":
                            hit.append(pred == str(p))
                        else:
                            hit.append(pred == f"{wd}{p}")
                            hit_per.append(pred[1] == str(p))
                            hit_wd.append(pred[0] == wd)
                    r = dict(features=fs, train="+".join(train), test=test, target=target, model=model, right=np.mean(hit))
                    if target == "slot":
                        r.update(period_from_slot=np.mean(hit_per), weekday_from_slot=np.mean(hit_wd))
                    rows.append(r)
            N(f"[P] {fs} {'+'.join(train)} -> {test}: " + "; ".join(
                f"{m} period {pct([r for r in rows if r['features'] == fs and r['train'] == '+'.join(train) and r['test'] == test and r['target'] == 'period' and r['model'] == m][0]['right'])}, "
                f"slot {pct([r for r in rows if r['features'] == fs and r['train'] == '+'.join(train) and r['test'] == test and r['target'] == 'slot' and r['model'] == m][0]['right'])}"
                for m in MODELS))
    return pd.DataFrame(rows)


def task_c():
    J = W.judgement()
    S = W.schedule()
    P, _ = T64.room_periods(J, S)
    A = P[P.booking.isin(["授業", "なし"]) & P.react.notna()].copy()
    A["y"] = (A.booking == "授業").astype(int)
    Tr = A[A.week == "w1"]
    out = []
    for model in MODELS:
        clf = make(model).fit(Tr[T64.FEAT].values, Tr.y.values)
        for te in ("w2", "w3"):
            Te = A[A.week == te]
            p = clf.predict_proba(Te[T64.FEAT].values)[:, 1]
            node = Te.room.isin(["5251", "5351", "5451"]).values
            out.append(dict(model=model, test=te, auc_node=roc_auc_score(Te.y[node], p[node]), auc_all=roc_auc_score(Te.y, p)))
    C = pd.DataFrame(out)
    for model in MODELS:
        x = C[C.model == model]
        N(f"[C] {model}: train w1, AUC rooms with a node inside week 2 {x[x.test == 'w2'].auc_node.iloc[0]:.3f}, week 3 "
          f"{x[x.test == 'w3'].auc_node.iloc[0]:.3f}; all rooms {x[x.test == 'w2'].auc_all.iloc[0]:.3f}, {x[x.test == 'w3'].auc_all.iloc[0]:.3f}")
    return C


def main():
    J = W.judgement()
    t, X = W.data()
    F = T66.build(J, X)
    slot, keys = T66.slots(J)
    N("[setup] weekdays only; a period gets the class with the largest mean probability over its windows; chance: period 16.67 %, "
      "weekday x period 3.33 %")
    P = task_p(F, slot, keys)
    P.to_csv(os.path.join(W.HERE, "t69_five_models_table.csv"), index=False, float_format="%.4f")
    for fs in ("F1", "F0"):
        for scheme, tests in (("one week (w1 -> w2, w3)", ["w1"]), ("two weeks (three tests)", ["w1+w2", "w1+w3", "w2+w3"])):
            x = P[(P.features == fs) & P.train.isin(tests)]
            g = x.groupby(["target", "model"]).right.mean().unstack(0)
            N(f"[P] {fs}, {scheme}, mean: " + "; ".join(f"{m} period {pct(g.loc[m, 'period'])}, slot {pct(g.loc[m, 'slot'])}" for m in MODELS))
    C = task_c()
    C.to_csv(os.path.join(W.HERE, "t69_five_models_auc.csv"), index=False, float_format="%.4f")
    figure(P, C)
    N.save()


def figure(P, C):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 3, figsize=(21, 6), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]))
    x = np.arange(len(MODELS))
    for a_, target, title, ch in ((ax[0], "period", "何限か（6択）", 1 / 6), (ax[1], "slot", "曜日・時限まで（30択）", 1 / 30)):
        wb = 0.2
        for k, (fs, tests, col, lab) in enumerate((("F1", ["w1"], "#f2b48f", "ノードごと・第1週で学習"),
                                                   ("F1", ["w1+w2", "w1+w3", "w2+w3"], "#d0632b", "ノードごと・2週で学習"),
                                                   ("F0", ["w1"], "#a8c5e2", "148リンク・第1週で学習"),
                                                   ("F0", ["w1+w2", "w1+w3", "w2+w3"], "#2a6fb0", "148リンク・2週で学習"))):
            v = [P[(P.features == fs) & P.train.isin(tests) & (P.target == target) & (P.model == m)].right.mean() * 100 for m in MODELS]
            a_.bar(x + (k - 1.5) * wb, v, wb, color=col, label=lab)
            for xi, vi in zip(x + (k - 1.5) * wb, v):
                a_.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=7.5)
        a_.axhline(ch * 100, color="#111111", lw=1.3, ls="--", label="偶然")
        a_.set_xticks(x); a_.set_xticklabels([NAME[m] for m in MODELS], fontsize=9.5)
        a_.set_ylim(0, 100 if target == "period" else 45)
        a_.set_ylabel("当たった割合（%）")
        a_.set_title(f"{title}　テストの平均", fontsize=12, loc="left")
        a_.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    for k, (te, col) in enumerate((("w2", "#d0632b"), ("w3", "#3f8f4f"))):
        v = [C[(C.model == m) & (C.test == te)].auc_node.iloc[0] for m in MODELS]
        ax[2].bar(x + (k - 0.5) * 0.38, v, 0.38, color=col, label=f"{'第2週' if te == 'w2' else '第3週'}でテスト")
        for xi, vi in zip(x + (k - 0.5) * 0.38, v):
            ax[2].text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8.5)
    ax[2].axhline(0.5, color="#111111", lw=1.3, ls="--")
    ax[2].set_xticks(x); ax[2].set_xticklabels([NAME[m] for m in MODELS], fontsize=9, rotation=15)
    ax[2].set_ylim(0.4, 1.05)
    ax[2].set_ylabel("AUC")
    ax[2].set_title("部屋に授業があるか（第1週で学習）\n中にノードがある3部屋", fontsize=12, loc="left")
    ax[2].legend(frameon=False, fontsize=9, loc="lower right")
    for a_ in ax:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s in zip(ax, "abc"):
        a_.text(-0.08, 1.04, f"({s})", transform=a_.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_five_models")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--figure":            # redraw from the saved tables only
        figure(pd.read_csv(os.path.join(W.HERE, "t69_five_models_table.csv")),
               pd.read_csv(os.path.join(W.HERE, "t69_five_models_auc.csv")))
    else:
        main()
