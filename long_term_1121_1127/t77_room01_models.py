"""
t77: the 0/1 room answer (t72: is there a class in this room in this weekday period?) with many models, deep learning
included. RSSI sheet only, the 148 links usable in all three weeks, the 12 rooms whose bookings are known.

Example = room x class day x period 1-6; truth 1 = a class covers >= half the period, 0 = no booking at all (periods with
other bookings are left out). Training -> test: weeks 1+2 -> 3, 1+3 -> 2, 2+3 -> 1 (two weeks) and week 1 -> 2, 1 -> 3.

Models on the 444 values of a period (t70: per link sd, lev, brk), one model per room:
  logistic       L2, C 0.05, balanced (t72)
  tree           decision tree, max_depth 4, min_samples_leaf 3, balanced
  rf             random forest, 500 trees, balanced_subsample
  xgb            XGBoost, 300 trees, max_depth 3, learning rate 0.05, subsample 0.8, colsample 0.5, scale_pos_weight
  lgbm           LightGBM, 300 trees, 7 leaves, learning rate 0.05, min_child_samples 5, colsample 0.5, balanced
  svm            RBF, C 1, gamma "scale", balanced, standardised, Platt probabilities
(the settings of t69 were for thousands of windows; here a room has only 30-60 training periods, so the trees are
made smaller; all fixed beforehand, nothing tuned on the test week)
Deep learning (PyTorch), ONE network for all 12 rooms (12 outputs; a room's output is trained only on its labelled
periods; class weights per room), 5 seeds averaged, fixed settings:
  mlp            the 444 values -> 64 (ReLU, dropout 0.5) -> 12; Adam 1e-3, weight decay 1e-2, 300 epochs
  cnn            the 36-s series from 10 min before to 10 min after the period (200 steps), 2 channels per link
                 (value minus the same day 7:00-8:30 median; log SD/T of the window starting there) = 296 channels;
                 1x1 conv 296 -> 32, two dilated conv layers (k 5), mean and max over time -> dropout 0.5 -> 12;
                 trained on random 100-step crops (60 min), answered as the mean over 11 crops; 200 epochs
  gru            the same series -> linear 296 -> 32 -> GRU 32 -> mean over time -> 12; same training as cnn
Scores (pooled over rooms and tests): 0/1 accuracy at probability 0.5; within-period AUC (same period only, the time of
day cannot help); the pair test of t75 (periods where only this room or only another room on its floor has a class,
compared within the same period number so that the time of day cannot help).
"usual" = no radio (the period's share of class in the training weeks, t72).

Output fig_room01_models (.png/.pdf), t77_room01_models_numbers.txt, t77_room01_models.csv, t77_room01_answers.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t77_room01_models_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
TAB = ["logistic", "tree", "rf", "xgb", "lgbm", "svm"]
DEEP = ["mlp", "cnn", "gru"]
MODELS = ["usual"] + TAB + DEEP
NAME = {"usual": "電波なし（時限の傾向）", "logistic": "ロジスティック回帰", "tree": "決定木", "rf": "ランダムフォレスト",
        "xgb": "XGBoost", "lgbm": "LightGBM", "svm": "SVM", "mlp": "DL：全結合（MLP）", "cnn": "DL：1次元CNN", "gru": "DL：GRU"}
SEEDS = 5
PAD = 600          # 10 min before and after the period
STEPS = 200        # 120 min of 36-s samples
CROP = 100


def pct(x):
    return f"{100 * x:.2f} %"


def fill(Atr, Ate):
    med = np.nanmedian(Atr, 0)
    good = np.isfinite(med)
    return np.where(np.isfinite(Atr), Atr, med)[:, good], np.where(np.isfinite(Ate), Ate, med)[:, good]


def tab_prob(model, Ftr, y, Fte):
    if len(set(y)) < 2:
        return np.full(len(Fte), float(y[0]))
    if model == "logistic":
        return T72.radio_prob(Ftr, y, Fte)
    A, B = fill(Ftr, Fte)
    pos, neg = y.sum(), len(y) - y.sum()
    if model == "tree":
        m = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, class_weight="balanced", random_state=0)
    elif model == "rf":
        m = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=4, random_state=0)
    elif model == "xgb":
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                          scale_pos_weight=neg / max(pos, 1), tree_method="hist", n_jobs=4, random_state=0, verbosity=0)
    elif model == "lgbm":
        m = LGBMClassifier(n_estimators=300, num_leaves=7, learning_rate=0.05, min_child_samples=5, colsample_bytree=0.5,
                           class_weight="balanced", random_state=0, verbose=-1, n_jobs=4)
    else:
        m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                                                probability=True, random_state=0))
    m.fit(A, y)
    return m.predict_proba(B)[:, 1]


def sequences(J, X, meta):
    use = np.where(J["all"])[0]
    links = list(J["links"][use])
    lsd = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    raw = X[links].values
    d, s = J["d"], J["sec"]
    out = np.full((len(meta), 2 * len(links), STEPS), np.nan, np.float32)
    for k, r in enumerate(meta.itertuples()):
        dm = np.where(d == r.day)[0]
        sd_ = s[dm]
        early = dm[(sd_ >= W.hm("07:00")) & (sd_ < W.hm("08:30"))]
        base = np.nanmedian(raw[early], 0)
        a = W.hm(W.PERIODS[r.period][0]) - PAD
        idx = dm[(sd_ >= a) & (sd_ < a + 36 * STEPS)]
        idx = idx[np.argsort(s[idx])]
        n = len(idx)
        out[k, :len(links), :n] = (raw[idx] - base).T
        out[k, len(links):, :n] = lsd[idx].T
    return out


def deep_probs(kind, Ftab, Seq, Ylab, trm, tem):
    """one network for the 12 rooms; returns test probabilities (n_test x 12), mean of SEEDS seeds"""
    import torch
    import torch.nn as nn
    torch.set_num_threads(4)
    ytr = Ylab[trm]
    mask = (ytr >= 0).astype(np.float32)
    yb = np.clip(ytr, 0, 1).astype(np.float32)
    pos = (yb * mask).sum(0)
    neg = ((1 - yb) * mask).sum(0)
    pw = torch.tensor(np.where(pos > 0, neg / np.maximum(pos, 1), 1.0), dtype=torch.float32)
    if kind == "mlp":
        A, B = fill(Ftab[trm], Ftab[tem])
        sc = StandardScaler().fit(A)
        Xtr = torch.tensor(sc.transform(A), dtype=torch.float32)
        Xte = torch.tensor(sc.transform(B), dtype=torch.float32)
    else:
        S_tr, S_te = Seq[trm], Seq[tem]
        mu = np.nanmean(S_tr, axis=(0, 2), keepdims=True)
        sd = np.nanstd(S_tr, axis=(0, 2), keepdims=True) + 1e-6
        Xtr = torch.tensor(np.nan_to_num((S_tr - mu) / sd), dtype=torch.float32)
        Xte = torch.tensor(np.nan_to_num((S_te - mu) / sd), dtype=torch.float32)
    Ytr, Mtr = torch.tensor(yb), torch.tensor(mask)
    nin = Xtr.shape[1]

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Conv1d(nin, 32, 1), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.ReLU(),
                                   nn.Conv1d(32, 32, 5, padding=8, dilation=4), nn.ReLU())
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, 12))

        def forward(self, x):
            h = self.f(x)
            return self.head(torch.cat([h.mean(2), h.amax(2)], 1))

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(nin, 32)
            self.gru = nn.GRU(32, 32, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(32, 12))

        def forward(self, x):
            h, _ = self.gru(torch.relu(self.inp(x.transpose(1, 2))))
            return self.head(h.mean(1))

    preds = []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if kind == "mlp":
            net = nn.Sequential(nn.Linear(nin, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 12))
            epochs = 300
        else:
            net = CNN() if kind == "cnn" else GRU()
            epochs = 200
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-2)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
        for ep in range(epochs):
            net.train()
            if kind == "mlp":
                xb = Xtr
            else:
                st = rng.integers(0, STEPS - CROP + 1, len(Xtr))
                xb = torch.stack([Xtr[i, :, a:a + CROP] for i, a in enumerate(st)])
            opt.zero_grad()
            loss = (lossf(net(xb), Ytr) * Mtr).sum() / Mtr.sum()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            if kind == "mlp":
                p = torch.sigmoid(net(Xte)).numpy()
            else:
                p = np.mean([torch.sigmoid(net(Xte[:, :, a:a + CROP])).numpy() for a in range(0, STEPS - CROP + 1, 10)], 0)
        preds.append(p)
    return np.mean(preds, 0)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F, _ = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    Ylab = np.c_[[Y[r] for r in ROOMS]].T          # n x 12, -1 = left out
    Seq = sequences(J, X, meta)
    N(f"periods {len(meta)}, sequence array {Seq.shape}, missing share {np.isnan(Seq).mean():.4f}")
    try:
        import torch  # noqa: F401
        deep = DEEP
    except ImportError:
        deep = []
        N("PyTorch not installed: deep learning skipped")
    per = meta.period.values
    rows, answers = [], []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        P = {}
        for k in deep:
            P[k] = deep_probs(k, F, Seq, Ylab, trm, tem)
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
                prob[k] = tab_prob(k, F[tr], y[tr], F[tem])
            for k in deep:
                prob[k] = P[k][:, j]
            same_floor = [b for b in ROOMS if b != room and b[1] == room[1]]
            for k, p in prob.items():
                for dd, pp_, tt_, pr in zip(meta.day.values[tem][ok], per[tem][ok], yt, p[ok]):
                    answers.append(dict(train="+".join(train), test=test, room=room, day=dd, period=int(pp_), truth=int(tt_),
                                        model=k, prob=float(pr)))
                ps, npairs = pair_share(p, y[tem], same_floor, Y, tem, per[tem])
                rows.append(dict(train="+".join(train), test=test, room=room, model=k, n=int(ok.sum()),
                                 right=int(((p[ok] >= 0.5).astype(int) == yt).sum()),
                                 within_auc=T70.within(yt, p[ok], per[tem][ok]) if len(set(yt)) == 2 else np.nan,
                                 pair_share=ps, pair_n=npairs))
        N(f"{'+'.join(train)} -> {test} done")
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t77_room01_models.csv"), index=False, float_format="%.4f")
    pd.DataFrame(answers).to_csv(os.path.join(W.HERE, "t77_room01_answers.csv"), index=False, float_format="%.4f")
    summary(R)
    figure(R)
    N.save()


def pair_share(score, ya, others, Y, tem, per_te):
    """periods where only this room or only another room has a class, compared within the same period number"""
    num = den = 0.0
    for b in others:
        yb = Y[b][tem]
        for pp in range(1, 7):
            mp = per_te == pp
            sa, sb = score[mp & (ya == 1) & (yb == 0)], score[mp & (yb == 1) & (ya == 0)]
            if len(sa) and len(sb):
                cmp = sa[:, None] - sb[None, :]
                num += (cmp > 0).sum() + 0.5 * (cmp == 0).sum()
                den += cmp.size
    return (num / den if den else np.nan), den


def agg(z):
    return dict(accuracy=z.right.sum() / z.n.sum(), within_auc=z.within_auc.mean(),
                pair=(z.pair_share * z.pair_n).sum() / max(1, z.pair_n.sum()))


def summary(R):
    for sch in ("two weeks", "one week"):
        x = R[R.train.str.contains(r"\+") == (sch == "two weeks")]
        for grp, m in (("node rooms", x.room.isin(NODE_ROOMS)), ("other rooms", ~x.room.isin(NODE_ROOMS)), ("all 12 rooms", x.room.notna())):
            for k in [k for k in MODELS if k in set(x.model)]:
                a = agg(x[m & (x.model == k)])
                N(f"[{sch}] {grp}: {k}: 0/1 right {pct(a['accuracy'])}, within-period AUC {a['within_auc']:.3f}, "
                  f"same-period same-floor pair test {pct(a['pair'])}")


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t77_room01_models.csv"), dtype={"room": str})
    models = [k for k in MODELS if k in set(R.model)]
    fig, ax = plt.subplots(1, 3, figsize=(19, 6.2), sharey=False)
    x = R[R.train.str.contains(r"\+")]
    groups = [("中にノードがある3部屋", x.room.isin(NODE_ROOMS)), ("ほかの9部屋", ~x.room.isin(NODE_ROOMS))]
    col = {"usual": "#ffffff", "logistic": "#9aa4b1", "tree": "#c9c9c9", "rf": "#3f8f4f", "xgb": "#6f9fd8", "lgbm": "#2f6db3",
           "svm": "#8e3b8e", "mlp": "#f2b48a", "cnn": "#d0632b", "gru": "#8a3a12"}
    for a_, (metric, title, lo, hi) in zip(ax, (("accuracy", "0/1 の正解率（%）", 0.6, 1.0),
                                                ("within_auc", "同じ時限どうしの AUC（時間帯の助けなし）", 0.3, 1.0),
                                                ("pair", "同じ時限で、同じ階のどの部屋かを見分けた割合（%）", 0.3, 1.0))):
        xs = np.arange(len(groups))
        wb = 0.8 / len(models)
        for j, k in enumerate(models):
            v = [agg(x[m & (x.model == k)])[metric] for _, m in groups]
            pos = xs + (j - (len(models) - 1) / 2) * wb
            a_.bar(pos, v, wb, color=col[k], edgecolor="#555555" if k == "usual" else "none", hatch="//" if k == "usual" else None,
                   lw=0.8, label=NAME[k])
            for p_, v_ in zip(pos, v):
                if np.isfinite(v_):
                    a_.text(p_, v_ + 0.006, f"{100 * v_:.0f}" if metric != "within_auc" else f"{v_:.2f}", ha="center",
                            fontsize=6.8, rotation=90, va="bottom")
        if metric != "accuracy":
            a_.axhline(0.5, color="#111111", lw=1.1, ls="--")
        a_.set_xticks(xs); a_.set_xticklabels([g for g, _ in groups], fontsize=10)
        a_.set_ylim(lo, hi + 0.08)
        ticks = np.arange(lo, hi + 0.001, 0.1)
        a_.set_yticks(ticks)
        a_.set_yticklabels([f"{t_:.1f}" if metric == "within_auc" else f"{int(round(100 * t_))}" for t_ in ticks])
        a_.set_title(title, fontsize=11, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.08))
    fig.suptitle("授業があるか 0/1：モデルのくらべ（2週で学習、3テストの合計）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_room01_models")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    elif "--summary" in sys.argv:
        R = pd.read_csv(os.path.join(W.HERE, "t77_room01_models.csv"), dtype={"room": str})
        head = [l for l in open(N.path, encoding="utf-8").read().splitlines() if not l.startswith("[")]
        for l in head:
            N(l)
        summary(R)
        figure(R)
        N.save()
    else:
        main()
