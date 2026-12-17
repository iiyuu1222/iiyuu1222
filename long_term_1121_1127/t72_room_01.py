"""
t72: answer 0 or 1 for every room and weekday period: "is there a class in this room now?" and count how often it is right.
RSSI sheet only, the 148 links usable in all three weeks, the 12 rooms whose bookings are known (as t70).

Example = room x class day x period 1-6; truth 1 = a class covers >= half the period, 0 = no booking at all
(periods with other bookings only, e.g. meetings or clubs, are left out, as in t64 and t70).
Training -> test: weeks 1+2 -> 3, 1+3 -> 2, 2+3 -> 1 (two weeks), week 1 -> 2 and 1 -> 3 (one week).
Everything is fixed beforehand; nothing is tuned on the test week. Answers (1 = class):
  none          always 0 (reference: the share of no-class periods)
  usual         no radio: 1 if this room had a class in this period (1-6) on at least half of the training days
  radio         radio only: the t70 logistic regression (148 links x sd, lev, brk; L2, C = 0.05, balanced classes),
                1 if its probability >= 0.5
  radio+period  both: a small logistic regression on [logit of the radio probability, the period share], fitted on the
                training weeks with leave-one-day-out values (so the radio part is judged on days it was not fitted on)
  timetable     reference that needs the booking table, not radio: 1 if the same weekday and period had a class in
                the training weeks (either week, when two)
Scores, pooled over rooms and tests: accuracy, share of class periods found (recall), share of "class" answers that
were right (precision), and accuracy on the periods where the room did NOT do what it usually does in that period
(truth differs from the "usual" answer): only the radio can get those right.

Output fig_room_01 (.png/.pdf), t72_room_01_numbers.txt, t72_room_01_scores.csv, t72_room_01_answers.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import three_weeks as W
import t70_room_all_links as T70
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t72_room_01_numbers.txt"))
ROOMS, NODE_ROOMS, SCHEMES = T70.ROOMS, T70.NODE_ROOMS, T70.SCHEMES
METHODS = ["none", "usual", "radio", "radio+period", "timetable"]
NAMES = {"none": "いつも「なし」", "usual": "時限の傾向だけ（電波なし）", "radio": "電波だけ",
         "radio+period": "電波＋時限の傾向", "timetable": "参考：前の週の予約表どおり"}


def pct(x):
    return f"{100 * x:.2f} %"


def radio_prob(Ftr, ytr, Fte):
    if len(set(ytr)) < 2:
        return np.full(len(Fte), float(ytr[0]))
    med = np.nanmedian(Ftr, 0)
    good = np.isfinite(med)
    A = np.where(np.isfinite(Ftr), Ftr, med)[:, good]
    B = np.where(np.isfinite(Fte), Fte, med)[:, good]
    scl = StandardScaler().fit(A)
    lr = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(scl.transform(A), ytr)
    return lr.predict_proba(scl.transform(B))[:, 1]


def share(y, per, per_q, fallback):
    return np.array([y[per == p].mean() if (per == p).any() else fallback for p in per_q])


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def answers(meta, F, Y):
    rows = []
    wd = pd.to_datetime(meta.day).dt.dayofweek.values
    for train, test in SCHEMES:
        trm = meta.week.isin(train).values
        tem = (meta.week == test).values
        for room in ROOMS:
            y = Y[room]
            tr, te = trm & (y >= 0), tem & (y >= 0)
            if not tr.any() or not te.any():
                continue
            ytr, per_tr = y[tr], meta.period.values[tr]
            per_te = meta.period.values[te]
            s_per = share(ytr, per_tr, per_te, ytr.mean())
            p_rad = radio_prob(F[tr], ytr, F[te])
            # leave-one-day-out values on the training weeks for the small combining model
            days_tr = meta.day.values[tr]
            oof_rad, oof_per = np.zeros(tr.sum()), np.zeros(tr.sum())
            for dd in np.unique(days_tr):
                m = days_tr == dd
                oof_rad[m] = radio_prob(F[tr][~m], ytr[~m], F[tr][m])
                oof_per[m] = share(ytr[~m], per_tr[~m], per_tr[m], ytr[~m].mean())
            if len(set(ytr)) < 2:
                p_both = np.full(te.sum(), float(ytr[0]))
            else:
                Z = np.c_[logit(oof_rad), oof_per]
                st = LogisticRegression(max_iter=2000).fit(Z, ytr)
                p_both = st.predict_proba(np.c_[logit(p_rad), s_per])[:, 1]
            # timetable reference: same weekday and period in the training weeks (other bookings count as no class)
            tt = []
            for d_, p_ in zip(wd[te], per_te):
                m = trm & (wd == d_) & (meta.period.values == p_)
                tt.append(int((y[m] == 1).any()))
            ans = dict(none=np.zeros(te.sum(), int), usual=(s_per >= 0.5).astype(int), radio=(p_rad >= 0.5).astype(int),
                       **{"radio+period": (p_both >= 0.5).astype(int)}, timetable=np.array(tt))
            for i, (dd, p_) in enumerate(zip(meta.day.values[te], per_te)):
                rows.append(dict(train="+".join(train), test=test, room=room, day=dd, period=int(p_), truth=int(y[te][i]),
                                 p_radio=p_rad[i], p_both=p_both[i], **{k: int(v[i]) for k, v in ans.items()}))
    return pd.DataFrame(rows)


def scores(A):
    out = []
    for sch in ("two weeks", "one week"):
        x = A[A.train.str.contains(r"\+")] if sch == "two weeks" else A[~A.train.str.contains(r"\+")]
        for grp, m in (("node rooms", x.room.isin(NODE_ROOMS)), ("other rooms", ~x.room.isin(NODE_ROOMS)), ("all 12 rooms", x.room.notna())):
            z = x[m]
            unusual = z.truth != z.usual
            for k in METHODS:
                a = z[k]
                out.append(dict(scheme=sch, group=grp, method=k, n=len(z), n_class=int(z.truth.sum()),
                                accuracy=(a == z.truth).mean(),
                                recall=((a == 1) & (z.truth == 1)).sum() / max(1, (z.truth == 1).sum()),
                                precision=((a == 1) & (z.truth == 1)).sum() / max(1, (a == 1).sum()),
                                n_unusual=int(unusual.sum()),
                                accuracy_unusual=(a[unusual] == z.truth[unusual]).mean() if unusual.any() else np.nan))
    return pd.DataFrame(out)


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F, names = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    A = answers(meta, F, Y)
    A.to_csv(os.path.join(W.HERE, "t72_room_01_answers.csv"), index=False, float_format="%.4f")
    R = scores(A)
    R.to_csv(os.path.join(W.HERE, "t72_room_01_scores.csv"), index=False, float_format="%.4f")
    for r in R.itertuples():
        N(f"[{r.scheme}] {r.group} ({r.n} room-periods, {r.n_class} with class): {r.method}: right {pct(r.accuracy)}, "
          f"class found {pct(r.recall)}, 'class' answers right {pct(r.precision)}; "
          f"on the {r.n_unusual} periods unlike the room's usual: right {pct(r.accuracy_unusual)}")
    x = A[A.train.str.contains(r"\+")]
    for room in ROOMS:
        z = x[x.room == room]
        N(f"[two weeks]   {room}: " + ", ".join(f"{k} {pct((z[k] == z.truth).mean())}" for k in METHODS) +
          f" ({len(z)} room-periods, {int(z.truth.sum())} with class)")
    figure(A, R)
    N.save()


def figure(A=None, R=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import t29_map as M
    M._font()
    if A is None:
        A = pd.read_csv(os.path.join(W.HERE, "t72_room_01_answers.csv"), dtype={"room": str})
        R = pd.read_csv(os.path.join(W.HERE, "t72_room_01_scores.csv"))
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1.25], hspace=0.38, wspace=0.14)
    show = ["none", "usual", "radio", "timetable"]
    cols = {"none": "#d9d9d9", "usual": "#9aa4b1", "radio": "#d0632b", "timetable": "#ffffff"}

    def bars(a_, xs, table, wb):
        for j, k in enumerate(table):
            v = table[k]
            a_.bar(xs + (j - (len(table) - 1) / 2) * wb, v, wb, color=cols[k], edgecolor="#555555" if k == "timetable" else "none",
                   hatch="//" if k == "timetable" else None, lw=0.8, label=NAMES[k])
            for xi, vi in zip(xs + (j - (len(table) - 1) / 2) * wb, v):
                a_.text(xi, vi + 0.012, f"{100 * vi:.0f}", ha="center", fontsize=8)
        a_.set_ylim(0, 1.32)
        a_.set_yticks(np.arange(0, 1.01, 0.2)); a_.set_yticklabels([f"{int(100 * v)}" for v in np.arange(0, 1.01, 0.2)])
        a_.set_ylabel("正解率（%）")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)

    a_ = fig.add_subplot(gs[0, 0])
    groups = [("two weeks", "node rooms"), ("two weeks", "other rooms"), ("one week", "node rooms"), ("one week", "other rooms")]
    bars(a_, np.arange(4), {k: [R[(R.scheme == s_) & (R.group == g) & (R.method == k)].accuracy.iloc[0] for s_, g in groups] for k in show}, 0.2)
    lab = []
    for s_, g in groups:
        n = R[(R.scheme == s_) & (R.group == g)].iloc[0]
        lab.append(f"{'中にノードがある3部屋' if g == 'node rooms' else 'ほかの9部屋'}\n{'2週で学習' if s_ == 'two weeks' else '1週で学習'}（{n.n}時限）")
    a_.set_xticks(np.arange(4)); a_.set_xticklabels(lab, fontsize=9.5)
    a_.set_title("授業があるか 0/1 で答えた正解率", fontsize=12, loc="left")
    a_.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    a_.text(-0.09, 1.03, "(a)", transform=a_.transAxes, fontsize=12)
    a_ = fig.add_subplot(gs[0, 1])
    x = A[A.train.str.contains(r"\+")]
    tab = {k: [(x[x.room == r][k] == x[x.room == r].truth).mean() for r in ROOMS] for k in ["usual", "radio", "timetable"]}
    bars(a_, np.arange(len(ROOMS)), tab, 0.27)
    a_.set_xticks(np.arange(len(ROOMS)))
    a_.set_xticklabels([f"{r}\n（ノード）" if r in NODE_ROOMS else r for r in ROOMS], fontsize=9)
    a_.set_title("部屋ごと（2週で学習、3つのテストの合計）", fontsize=12, loc="left")
    a_.text(-0.07, 1.03, "(b)", transform=a_.transAxes, fontsize=12)
    # (c) the answers of "radio + period" for week 3 (trained on weeks 1 and 2)
    a_ = fig.add_subplot(gs[1, :])
    z = A[(A.train == "w1+w2") & (A.test == "w3")]
    days = [d for d in W.CLASS_DAYS if W.week_of(d) == "w3"]
    wdn = "月火水木金"
    grid = np.full((len(ROOMS), 30), -1)
    for room_, day_, per_, a, t_ in zip(z.room, z.day, z.period, z["radio"], z.truth):
        i = ROOMS.index(room_)
        j = days.index(day_) * 6 + per_ - 1
        grid[i, j] = {(1, 1): 0, (0, 0): 1, (0, 1): 2, (1, 0): 3}[(a, t_)]
    cmap = {0: "#2f6db3", 1: "#eeeeee", 2: "#e08a2c", 3: "#8e3b8e", -1: "#ffffff"}
    mark = {2: "見", 3: "空"}
    for i in range(len(ROOMS)):
        for j in range(30):
            g = grid[i, j]
            if g == -1:
                a_.add_patch(plt.Rectangle((j + 0.06, i + 0.08), 0.88, 0.84, facecolor="#ffffff", edgecolor="#b0b0b0",
                                           lw=0.6, hatch="..."))
            else:
                a_.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cmap[g], edgecolor="#ffffff", lw=2))
            if g in mark:
                a_.text(j + 0.5, i + 0.52, mark[g], ha="center", va="center", fontsize=9, color="#ffffff")
    a_.set_xlim(0, 30); a_.set_ylim(len(ROOMS), 0)
    a_.set_xticks(np.arange(30) + 0.5); a_.set_xticklabels([str(p) for _ in days for p in range(1, 7)], fontsize=8.5)
    for k, d in enumerate(days):
        a_.text(k * 6 + 3, len(ROOMS) + 1.3, f"{d[5:7].lstrip('0')}/{d[8:].lstrip('0')}（{wdn[k]}）", ha="center", fontsize=10)
        if k:
            a_.axvline(k * 6, color="#333333", lw=1.2)
    a_.set_yticks(np.arange(len(ROOMS)) + 0.5)
    a_.set_yticklabels([f"{r}（ノード）" if r in NODE_ROOMS else r for r in ROOMS], fontsize=9.5)
    for sp in a_.spines.values():
        sp.set_visible(False)
    a_.tick_params(length=0)
    ok = (z["radio"] == z.truth).mean()
    a_.set_title(f"第3週（第1・2週で学習）の「電波だけ」の答え：正解 {100 * ok:.2f} %", fontsize=12, loc="left")
    a_.legend(handles=[Patch(facecolor=cmap[0], label="授業あり・当たり"), Patch(facecolor=cmap[1], label="授業なし・当たり"),
                       Patch(facecolor=cmap[2], label="見＝見逃し（授業ありを「なし」）"), Patch(facecolor=cmap[3], label="空＝空振り（なしを「あり」）"),
                       Patch(facecolor="#ffffff", edgecolor="#999999", hatch="...", label="対象外（授業以外の予約）")],
              frameon=False, fontsize=9.5, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.13))
    a_.text(-0.07, 1.03, "(c)", transform=a_.transAxes, fontsize=12)
    save(fig, "fig_room_01")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
