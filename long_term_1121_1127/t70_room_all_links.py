"""
t70: with the few nodes we have, can more rooms be read? "Is there a class in this room in this period?" for each of
the 12 rooms, using ALL usable links (not only the links whose ellipse covers the room) and three kinds of values.
RSSI sheet only, weekdays only, the 148 links usable in all three weeks.

Why: (t64, t69) only the rooms with a node inside could be read (AUC 0.86-0.94); the other rooms were at chance with the
links over them. Three things had not been tried:
  1. links chosen by the data for each room, not by the ellipse (people change the signal near the nodes, t58);
  2. the LEVEL of the signal (many bodies in a room may weaken a link a little for the whole period), taken against the
     same day early morning 7:00-8:30 (no classes yet) so that the slow drift between days and weeks cancels (t54);
  3. the BREAKS around the period: people go in before it starts and come out after it ends (t59).
Example = room x class day x period 1-6; label 1 = a class covers >= half the period, 0 = no booking at all.
Features for every link (148 each):
  sd     mean log(SD/T) of the windows wholly inside the period
  lev    mean of the 36-s values inside the period minus the median of 7:00-8:30 of the same day
  brk    mean log(SD/T) of the windows overlapping the 10-min break (or lunch) just before and just after the period
Per room model, fixed beforehand: the k features (k = 5, from all 444 or from one kind) with the largest |AUC - 0.5|
on the training weeks, each turned so that "higher = class", standardised on the training weeks and averaged
(a simple vote of the k best single features). Also an L2 logistic regression on all features (C = 0.05).
Training -> test: weeks 1+2 -> 3, 1+3 -> 2, 2+3 -> 1 (two weeks to train: one week has only 30 periods per room),
and week 1 -> weeks 2, 3. A room-test is scored only when the test week has both classes and no-booking periods.
Compared with the earlier way (the 6 summary values of the links over the room, logistic regression).
Checks that the room itself is read, not only the time of day or the whole building:
  period-only   no radio: the share of class periods of that room in the same period of the training weeks
  building      one number: the mean of sd and brk over all links (how busy the building is)
  within-period AUC: only pairs of a class period and a no-booking period that are the SAME period (1-6) on different
                days are compared, so the time of day cannot help (the period-only score gives 0.5 there).

Output fig_room_all_links (.png/.pdf), t70_room_numbers.txt, t70_room_auc.csv, t70_room_links.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import t64_ml_weeks as T64
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t70_room_numbers.txt"))
ROOMS = [r for r in W.ROOMS13 if r != "5271"]
NODE_ROOMS = ["5251", "5351", "5451"]
SCHEMES = [(("w1", "w2"), "w3"), (("w1", "w3"), "w2"), (("w2", "w3"), "w1"), (("w1",), "w2"), (("w1",), "w3")]
GAPS = {1: (("08:30", "09:00"), ("10:40", "10:50")), 2: (("10:40", "10:50"), ("12:30", "13:20")),
        3: (("12:30", "13:20"), ("15:00", "15:10")), 4: (("15:00", "15:10"), ("16:50", "17:00")),
        5: (("16:50", "17:00"), ("18:40", "18:50")), 6: (("18:40", "18:50"), ("20:30", "21:00"))}
K = 5


def pct(x):
    return f"{100 * x:.2f} %"


def period_features(J, X):
    use = np.where(J["all"])[0]
    links = list(J["links"][use])
    lsd = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    raw = X[links].values
    d, s = J["d"], J["sec"]
    rows, feats = [], []
    for day in W.CLASS_DAYS:
        dm = d == day
        early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
        base = np.nanmedian(raw[early], 0)
        for p, (a, b) in W.PERIODS.items():
            inside = dm & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
            during = dm & (s >= W.hm(a)) & (s < W.hm(b))
            brk = np.zeros(len(d), bool)
            for g0, g1 in GAPS[p]:
                brk |= dm & (s < W.hm(g1)) & (s + W.WIN > W.hm(g0))
            f = np.concatenate([np.nanmean(lsd[inside], 0), np.nanmean(raw[during], 0) - base, np.nanmean(lsd[brk], 0)])
            feats.append(f)
            rows.append(dict(day=day, week=W.week_of(day), period=p))
    names = [f"sd:{l}" for l in links] + [f"lev:{l}" for l in links] + [f"brk:{l}" for l in links]
    return pd.DataFrame(rows), np.array(feats), names


def labels(S, meta):
    out = {}
    for room in ROOMS:
        y = []
        for r in meta.itertuples():
            a, b = W.PERIODS[r.period]
            bc, bo = W.booked(S, r.day, room, W.hm(a), W.hm(b))
            y.append(1 if bc >= 0.5 else (0 if bc + bo == 0 else -1))
        out[room] = np.array(y)
    return out


def vote(Xtr, ytr, Xte, cols, k=K):
    """the k single features with the largest |AUC - 0.5| on the training weeks, turned and averaged"""
    aucs = []
    for j in cols:
        x = Xtr[:, j]
        m = np.isfinite(x)
        if m.sum() < 10 or len(set(ytr[m])) < 2:
            aucs.append(0.5)
            continue
        aucs.append(roc_auc_score(ytr[m], x[m]))
    aucs = np.array(aucs)
    order = np.argsort(-np.abs(aucs - 0.5))[:k]
    pick = [cols[i] for i in order]
    sign = np.sign(aucs[order] - 0.5)
    mu = np.nanmean(Xtr[:, pick], 0)
    sd = np.nanstd(Xtr[:, pick], 0) + 1e-9
    Z = (Xte[:, pick] - mu) / sd * sign
    Z = np.where(np.isfinite(Z), Z, 0)
    return Z.mean(1), pick, aucs[order]


def within(y, score, period):
    """AUC counting only (class, no-booking) pairs of the same period; NaN if no such pair"""
    num = den = 0.0
    for p in np.unique(period):
        m = period == p
        pos, neg = score[m & (y == 1)], score[m & (y == 0)]
        if len(pos) and len(neg):
            cmp = pos[:, None] - neg[None, :]
            num += (cmp > 0).sum() + 0.5 * (cmp == 0).sum()
            den += cmp.size
    return num / den if den else np.nan


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F, names = period_features(J, X)
    Y = labels(S, meta)
    n = len(names) // 3
    kinds = {"all": list(range(3 * n)), "sd": list(range(n)), "lev": list(range(n, 2 * n)), "brk": list(range(2 * n, 3 * n))}
    # the earlier way (t64): 6 values of the links over the room
    P, _ = T64.room_periods(J, S)
    P = P.set_index(["room", "day", "period"])
    rows, picks = [], []
    for train, test in SCHEMES:
        trm = meta.week.isin(train).values
        tem = (meta.week == test).values
        for room in ROOMS:
            y = Y[room]
            tr, te = trm & (y >= 0), tem & (y >= 0)
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            r = dict(train="+".join(train), test=test, room=room, n_test=int(te.sum()), class_share=float(y[te].mean()))
            for kind, cols in kinds.items():
                sc, pick, a = vote(F[tr], y[tr], F[te], cols)
                r[f"vote_{kind}"] = roc_auc_score(y[te], sc)
                if kind == "all":
                    picks.append(dict(train="+".join(train), test=test, room=room,
                                      **{f"f{i + 1}": f"{names[c]} ({x:.2f})" for i, (c, x) in enumerate(zip(pick, a))}))
            Xtr, Xte = F[tr], F[te]
            med = np.nanmedian(Xtr, 0)
            good = np.isfinite(med)
            Xtr = np.where(np.isfinite(Xtr), Xtr, med)[:, good]
            Xte = np.where(np.isfinite(Xte), Xte, med)[:, good]
            scl = StandardScaler().fit(Xtr)
            lr = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(scl.transform(Xtr), y[tr])
            r["lr_all"] = roc_auc_score(y[te], lr.predict_proba(scl.transform(Xte))[:, 1])
            # earlier way
            key = [(room, d_, p_) for d_, p_ in zip(meta.day, meta.period)]
            E = P.reindex(key)[T64.FEAT].values
            if np.isfinite(E[tr]).all() and np.isfinite(E[te]).all():
                s2 = StandardScaler().fit(E[tr])
                lr2 = LogisticRegression(class_weight="balanced", max_iter=2000).fit(s2.transform(E[tr]), y[tr])
                r["earlier"] = roc_auc_score(y[te], lr2.predict_proba(s2.transform(E[te]))[:, 1])
            else:
                r["earlier"] = np.nan
            # checks
            yt = y[te]
            per_tr = meta.period.values[tr]
            share = {p: (y[tr][per_tr == p].mean() if (per_tr == p).any() else y[tr].mean()) for p in range(1, 7)}
            s_per = np.array([share[p] for p in meta.period.values[te]])
            bld = np.nanmean(F[:, kinds["sd"] + kinds["brk"]], 1)
            s_bld = bld[te]
            s_lr = lr.predict_proba(scl.transform(Xte))[:, 1]
            s_vote, _, _ = vote(F[tr], y[tr], F[te], kinds["all"])
            r["period_only"] = roc_auc_score(yt, s_per)
            r["building"] = roc_auc_score(yt, s_bld)
            per_te = meta.period.values[te]
            r["w_lr_all"] = within(yt, s_lr, per_te)
            r["w_vote_all"] = within(yt, s_vote, per_te)
            r["w_building"] = within(yt, s_bld, per_te)
            if np.isfinite(r["earlier"]):
                s2_ = lr2.predict_proba(s2.transform(E[te]))[:, 1]
                r["w_earlier"] = within(yt, s2_, per_te)
            else:
                r["w_earlier"] = np.nan
            rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t70_room_auc.csv"), index=False, float_format="%.4f")
    pd.DataFrame(picks).to_csv(os.path.join(W.HERE, "t70_room_links.csv"), index=False)
    cols = ["earlier", "vote_all", "vote_sd", "vote_lev", "vote_brk", "lr_all", "period_only", "building"]
    wcols = ["w_earlier", "w_vote_all", "w_lr_all", "w_building"]
    for sch in ("two weeks", "one week"):
        x = R[R.train.str.contains(r"\+")] if sch == "two weeks" else R[~R.train.str.contains(r"\+")]
        for grp, m in (("rooms with a node inside", x.room.isin(NODE_ROOMS)), ("other rooms", ~x.room.isin(NODE_ROOMS))):
            y = x[m]
            N(f"[{sch}] {grp}: within-period AUC (same period only) " + ", ".join(f"{c} {y[c].mean():.3f}" for c in wcols) +
              f"; room-tests with within-period AUC >= 0.7: " + ", ".join(f"{c} {int((y[c] >= 0.7).sum())} of {int(y[c].notna().sum())}" for c in wcols))
    for sch in ("two weeks", "one week"):
        x = R[R.train.str.contains(r"\+")] if sch == "two weeks" else R[~R.train.str.contains(r"\+")]
        for grp, m in (("rooms with a node inside", x.room.isin(NODE_ROOMS)), ("other rooms", ~x.room.isin(NODE_ROOMS))):
            y = x[m]
            N(f"[{sch}] {grp} ({len(y)} room-tests): mean AUC " + ", ".join(f"{c} {y[c].mean():.3f}" for c in cols) +
              f"; room-tests with AUC >= 0.7: " + ", ".join(f"{c} {int((y[c] >= 0.7).sum())}" for c in cols))
        for room in ROOMS:
            y = x[x.room == room]
            if len(y):
                N(f"[{sch}]   {room}: " + ", ".join(f"{c} {y[c].mean():.3f}" for c in cols + wcols) + f" ({len(y)} tests)")
    figure(R)
    N.save()


def figure(R):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 2, figsize=(18, 6))
    groups = [("two weeks", R.train.str.contains(r"\+")), ("one week", ~R.train.str.contains(r"\+"))]
    panels = [(ax[0], [("period_only", "電波なし：その時限によく授業があるか", "#d9d9d9"), ("earlier", "これまで（上を通るリンク）", "#9aa4b1"),
                       ("vote_all", "全リンク・良い5つの値", "#3f8f4f"), ("lr_all", "全リンク・ロジスティック回帰", "#d0632b")],
               "ふつうの AUC（時間帯の傾向も入る）"),
              (ax[1], [("w_building", "建物全体のにぎやかさ（1つの値）", "#d9d9d9"), ("w_earlier", "これまで（上を通るリンク）", "#9aa4b1"),
                       ("w_vote_all", "全リンク・良い5つの値", "#3f8f4f"), ("w_lr_all", "全リンク・ロジスティック回帰", "#d0632b")],
               "同じ時限どうしの AUC（時間帯の助けなし）")]
    labels = []
    for sch, _ in groups:
        for grp in ("中にノードがある3部屋", "ほかの9部屋"):
            labels.append(f"{grp}\n{'2週で学習' if sch == 'two weeks' else '1週で学習'}")
    xs = np.arange(len(labels))
    for a_, cols, title in panels:
        wb = 0.2
        for k, (c, lab, col) in enumerate(cols):
            v = []
            for sch, m in groups:
                x = R[m]
                for node in (True, False):
                    y = x[x.room.isin(NODE_ROOMS) == node][c]
                    v.append(y.mean())
            a_.bar(xs + (k - 1.5) * wb, v, wb, color=col, label=lab)
            for xi, vi in zip(xs + (k - 1.5) * wb, v):
                if np.isfinite(vi):
                    a_.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8)
        a_.axhline(0.5, color="#111111", lw=1.2, ls="--")
        a_.set_xticks(xs); a_.set_xticklabels(labels, fontsize=9.5)
        a_.set_ylim(0.3, 1.12)
        a_.set_ylabel("AUC（部屋に授業があるか、テストの平均）")
        a_.set_title(title, fontsize=12, loc="left")
        a_.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s_ in zip(ax, "ab"):
        a_.text(-0.07, 1.03, f"({s_})", transform=a_.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_room_all_links")


if __name__ == "__main__":
    main()
