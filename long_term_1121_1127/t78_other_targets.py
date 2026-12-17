"""
t78: what else can the radio tell, with machine learning? RSSI sheet only, the 148 links usable in all three weeks,
the 12 rooms whose bookings are known. Training -> test: weeks 1+2 -> 3, 1+3 -> 2, 2+3 -> 1. Nothing tuned on the test.

(A) Other kinds of use. Per room, the t72 model (L2 logistic regression on the 444 values of a period, trained on
    WEEKDAY periods only: class = 1, no booking = 0) scores every period of the test week, weekends included. The
    other bookings (seminar/research, clubs, meetings, "other") were never seen in training. Questions:
      weekday: does an other booking look weaker than a class (fewer people) and stronger than an empty room?
      weekend: does the weekday model notice weekend use (other bookings) at all?
    AUC with pairs of the same room, the same test week and the same period number only (the time of day cannot help).
(B) How many rooms are in use. Target = the number of the 12 rooms with a class in a weekday period (and per floor:
    2F 6 rooms, 3F 4, 4F 2). No radio: the mean of the same period in the training weeks. Radio: a model of the
    difference from that mean from the 444 values (ridge regression alpha 100 on standardised values; LightGBM 300
    trees, 7 leaves, learning rate 0.05, min_child_samples 5, colsample 0.5), answer = no-radio mean + predicted
    difference. Scores: mean absolute error, and how well the difference from the usual is caught (correlation).

Output fig_other_targets (.png/.pdf), t78_other_targets_numbers.txt, t78_other_use_scores.csv, t78_room_count.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t78_other_targets_numbers.txt"))
ROOMS, NODE_ROOMS = T70.ROOMS, T70.NODE_ROOMS
SCHEMES = [s for s in T70.SCHEMES if len(s[0]) == 2]
ALL_DAYS = sum(W.WEEKS.values(), [])
FLOORS = {"2F": [r for r in ROOMS if r[1] == "2"], "3F": [r for r in ROOMS if r[1] == "3"], "4F": [r for r in ROOMS if r[1] == "4"]}


def pct(x):
    return f"{100 * x:.2f} %"


def period_features_days(J, X, days):
    use = np.where(J["all"])[0]
    links = list(J["links"][use])
    lsd = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    raw = X[links].values
    d, s = J["d"], J["sec"]
    rows, feats = [], []
    for day in days:
        dm = d == day
        early = dm & (s >= W.hm("07:00")) & (s < W.hm("08:30"))
        base = np.nanmedian(raw[early], 0)
        for p, (a, b) in W.PERIODS.items():
            inside = dm & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
            during = dm & (s >= W.hm(a)) & (s < W.hm(b))
            brk = np.zeros(len(d), bool)
            for g0, g1 in T70.GAPS[p]:
                brk |= dm & (s < W.hm(g1)) & (s + W.WIN > W.hm(g0))
            feats.append(np.concatenate([np.nanmean(lsd[inside], 0), np.nanmean(raw[during], 0) - base, np.nanmean(lsd[brk], 0)]))
            rows.append(dict(day=day, week=W.week_of(day), period=p, weekday=day in W.CLASS_DAYS))
    return pd.DataFrame(rows), np.array(feats)


def categories(S, meta):
    out = {}
    for room in ROOMS:
        c = []
        for r in meta.itertuples():
            a, b = W.PERIODS[r.period]
            bc, bo = W.booked(S, r.day, room, W.hm(a), W.hm(b))
            c.append("class" if bc >= 0.5 else ("other" if bo >= 0.5 else ("none" if bc + bo == 0 else "partial")))
        out[room] = np.array(c)
    return out


def pairs_auc(D, pos, neg, by=("room", "test", "period", "weekday")):
    num = den = 0.0
    for _, g in D.groupby(list(by)):
        a = g[g.cat.isin(pos)].score.values
        b = g[g.cat.isin(neg)].score.values
        if len(a) and len(b):
            cmp = a[:, None] - b[None, :]
            num += (cmp > 0).sum() + 0.5 * (cmp == 0).sum()
            den += cmp.size
    return (num / den if den else np.nan), int(den)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F = period_features_days(J, X, ALL_DAYS)
    C = categories(S, meta)
    # (A) other kinds of use, scored by the weekday class/no-booking model
    rows = []
    for train, test in SCHEMES:
        trm = meta.week.isin(train).values & meta.weekday.values
        tem = (meta.week == test).values
        for room in ROOMS:
            c = C[room]
            tr = trm & np.isin(c, ["class", "none"])
            y = (c[tr] == "class").astype(int)
            p = T72.radio_prob(F[tr], y, F[tem])
            for i, k in enumerate(np.where(tem)[0]):
                rows.append(dict(test=test, room=room, day=meta.day[k], period=int(meta.period[k]), weekday=bool(meta.weekday[k]),
                                 cat=c[k], score=p[i]))
    D = pd.DataFrame(rows)
    D = D[D.cat != "partial"]
    D.to_csv(os.path.join(W.HERE, "t78_other_use_scores.csv"), index=False, float_format="%.4f")
    for wk, lab in ((True, "weekday"), (False, "weekend")):
        x = D[D.weekday == wk]
        N(f"[A] {lab}: periods class {int((x.cat == 'class').sum())}, other booking {int((x.cat == 'other').sum())}, none {int((x.cat == 'none').sum())}; "
          f"mean probability class {x[x.cat == 'class'].score.mean():.3f}, other {x[x.cat == 'other'].score.mean():.3f}, "
          f"none {x[x.cat == 'none'].score.mean():.3f}; share answered 'in use' (>= 0.5): class {pct((x[x.cat == 'class'].score >= 0.5).mean())}, "
          f"other {pct((x[x.cat == 'other'].score >= 0.5).mean())}, none {pct((x[x.cat == 'none'].score >= 0.5).mean())}")
    for name, pos, neg, wk in (("weekday class vs other booking", ["class"], ["other"], True),
                               ("weekday other booking vs none", ["other"], ["none"], True),
                               ("weekday class vs none", ["class"], ["none"], True),
                               ("weekend other booking vs none", ["other", "class"], ["none"], False)):
        x = D[D.weekday == wk]
        a, n = pairs_auc(x, pos, neg)
        a2, n2 = pairs_auc(x, pos, neg, by=("room", "test", "weekday"))
        N(f"[A] {name}: AUC same room, test and period {a:.3f} ({n} pairs); same room and test, any period {a2:.3f} ({n2} pairs)")
    for grp, m in (("rooms with a node inside", D.room.isin(NODE_ROOMS)), ("other rooms", ~D.room.isin(NODE_ROOMS))):
        x = D[m]
        N(f"[A] {grp}: weekday class vs other {pairs_auc(x[x.weekday], ['class'], ['other'])[0]:.3f}, "
          f"weekday other vs none {pairs_auc(x[x.weekday], ['other'], ['none'])[0]:.3f}, "
          f"weekend other vs none {pairs_auc(x[~x.weekday], ['other', 'class'], ['none'])[0]:.3f}")
    # (B) how many rooms are in use
    wm = meta.weekday.values
    targets = {"12 rooms": ROOMS, **FLOORS}
    out = []
    for train, test in SCHEMES:
        trm = wm & meta.week.isin(train).values
        tem = wm & (meta.week == test).values
        for tname, rooms in targets.items():
            yall = np.sum([(C[r] == "class") for r in rooms], 0).astype(float)
            per = meta.period.values
            base = {p: yall[trm & (per == p)].mean() for p in range(1, 7)}
            b_tr = np.array([base[p] for p in per[trm]])
            b_te = np.array([base[p] for p in per[tem]])
            A, B = fill(F[trm], F[tem])
            sc = StandardScaler().fit(A)
            r1 = Ridge(alpha=100.0).fit(sc.transform(A), yall[trm] - b_tr).predict(sc.transform(B))
            r2 = LGBMRegressor(n_estimators=300, num_leaves=7, learning_rate=0.05, min_child_samples=5, colsample_bytree=0.5,
                               random_state=0, verbose=-1, n_jobs=4).fit(A, yall[trm] - b_tr).predict(B)
            for i, k in enumerate(np.where(tem)[0]):
                out.append(dict(test=test, target=tname, day=meta.day[k], period=int(per[k]), truth=yall[k], usual=b_te[i],
                                ridge=b_te[i] + r1[i], lgbm=b_te[i] + r2[i]))
    Q = pd.DataFrame(out)
    Q.to_csv(os.path.join(W.HERE, "t78_room_count.csv"), index=False, float_format="%.4f")
    for tname in targets:
        x = Q[Q.target == tname]
        dev = x.truth - x.usual
        msg = [f"[B] {tname}: mean {x.truth.mean():.2f} rooms in use (range {int(x.truth.min())}-{int(x.truth.max())}); "
               f"mean absolute error: no radio {np.abs(x.usual - x.truth).mean():.3f}"]
        for k in ("ridge", "lgbm"):
            msg.append(f"{k} {np.abs(x[k] - x.truth).mean():.3f} (difference from the usual caught: correlation "
                       f"{np.corrcoef(x[k] - x.usual, dev)[0, 1]:.3f}; exact count right {pct((np.round(x[k]) == x.truth).mean())})")
        msg.append(f"no radio exact {pct((np.round(x.usual) == x.truth).mean())}")
        N(", ".join(msg))
    figure(D, Q)
    N.save()


def fill(Atr, Ate):
    med = np.nanmedian(Atr, 0)
    good = np.isfinite(med)
    return np.where(np.isfinite(Atr), Atr, med)[:, good], np.where(np.isfinite(Ate), Ate, med)[:, good]


def figure(D=None, Q=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if D is None:
        D = pd.read_csv(os.path.join(W.HERE, "t78_other_use_scores.csv"), dtype={"room": str})
        Q = pd.read_csv(os.path.join(W.HERE, "t78_room_count.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1.2]))
    # (a) probability by kind of use
    a_ = ax[0]
    cats = [("class", True, "平日・授業", "#d0632b"), ("other", True, "平日・授業以外の予約", "#e8a33c"), ("none", True, "平日・予約なし", "#9aa4b1"),
            ("other", False, "土日・予約あり", "#6f9fd8"), ("none", False, "土日・予約なし", "#c9c9c9")]
    data, labs, cols = [], [], []
    for c, wk, lab, col in cats:
        x = D[(D.weekday == wk) & ((D.cat == c) | ((c == "other") & (not wk) & (D.cat == "class")))]
        data.append(x.score.values)
        labs.append(f"{lab}\n（{len(x)}）")
        cols.append(col)
    bp = a_.boxplot(data, widths=0.6, patch_artist=True, showfliers=False, medianprops=dict(color="#111111"))
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
    for i, v in enumerate(data):
        a_.text(i + 1, 1.04, f"{100 * (v >= 0.5).mean():.0f} %", ha="center", fontsize=9)
    a_.text(0.5, 1.10, "「使っている」と答えた割合", fontsize=9, ha="left")
    a_.axhline(0.5, color="#111111", lw=1, ls="--")
    a_.set_xticklabels(labs, fontsize=9)
    a_.set_ylim(-0.02, 1.16)
    a_.set_ylabel("平日の授業で学習したモデルの確率")
    a_.set_title("(a) 授業以外の予約・土日はどう見えるか", fontsize=11, loc="left")
    # (b) and (c) number of rooms in use
    x = Q[Q.target == "12 rooms"].sort_values(["test", "day", "period"])
    a_ = ax[1]
    a_.scatter(x.truth + np.random.default_rng(0).uniform(-0.15, 0.15, len(x)), x.lgbm, s=18, color="#2f6db3", label="電波（LightGBM）")
    a_.scatter(x.truth + np.random.default_rng(1).uniform(-0.15, 0.15, len(x)), x.usual, s=14, color="#c9c9c9", label="電波なし（時限の平均）")
    lim = [-0.5, 12.5]
    a_.plot(lim, lim, color="#111111", lw=1, ls="--")
    a_.set_xlim(lim); a_.set_ylim(lim)
    a_.set_xlabel("本当に授業があった部屋の数（12部屋のうち）")
    a_.set_ylabel("答えた部屋の数")
    a_.legend(frameon=False, fontsize=9, loc="upper left")
    a_.set_title("(b) 平日の時限ごとに、いくつの部屋で授業があるか", fontsize=11, loc="left")
    a_ = ax[2]
    targets = ["12 rooms", "2F", "3F", "4F"]
    tl = {"12 rooms": "12部屋", "2F": "2階（6部屋）", "3F": "3階（4部屋）", "4F": "4階（2部屋）"}
    xs = np.arange(len(targets))
    for j, (k, lab, col) in enumerate((("usual", "電波なし（時限の平均）", "#c9c9c9"), ("ridge", "電波（リッジ回帰）", "#6f9fd8"), ("lgbm", "電波（LightGBM）", "#2f6db3"))):
        v = [np.abs(Q[Q.target == t_][k] - Q[Q.target == t_].truth).mean() for t_ in targets]
        a_.bar(xs + (j - 1) * 0.26, v, 0.26, color=col, label=lab)
        for p_, v_ in zip(xs + (j - 1) * 0.26, v):
            a_.text(p_, v_ + 0.02, f"{v_:.2f}", ha="center", fontsize=8.5)
    a_.set_xticks(xs); a_.set_xticklabels([tl[t_] for t_ in targets])
    a_.set_ylabel("平均の外れ（部屋の数）")
    a_.legend(frameon=False, fontsize=9)
    a_.set_title("(c) 部屋の数の外れ（小さいほど良い）", fontsize=11, loc="left")
    for a_ in ax:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("ほかに何が当てられるか（2週で学習、3テスト）", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_other_targets")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
