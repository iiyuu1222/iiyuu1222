"""
t64: learn on one week, test on the others (supervised), and do the same situations fall into the same cluster?
RSSI sheet only, three weeks (three_weeks.py judgement), the 148 links usable in all three weeks (so that the features
mean the same in every week). No time-of-day or weekday feature is used: only the radio.

A. Does the room have a class? (one sample = room x class day x period 1-6)
   Label (reservation screens): 1 = a class covers >= half the period, 0 = no booking at all in the period; periods with
   other bookings (ゼミ・部活など) or partly booked are left out of A. Rooms: the 12 of the figures; a room with no
   usable link over it is left out.
   Features over the windows lying wholly inside the period and the links over the room (t46), with r = SD / T:
     react      share of link-windows judged reaction
     any        share of windows where at least one link reacts
     half       share of windows where at least half of the links react
     r_med      median over windows of the mean r over the links
     r_max      mean over windows of the largest r over the links
     r_p90      90th percentile of r over link-windows
   Models: logistic regression (standardised on the training week, class weights balanced) and random forest (300 trees,
   balanced). Train on one week, test on each other week (a 3 x 3 table). Baselines: always "class"; one feature with the
   threshold of best balanced accuracy on the training week; and, not from the radio, "copy the timetable" (the booking
   of the same room, weekday and period in the training week).
B. Break or class time? (one sample = window of class days; label 1 = centre in a 10-min break, 0 = centre in class
   time, more than 10 min from the start and end of the period). Features: log r of the 148 links. Logistic regression.
C. Clustering.
   C1  k-means (k = 2) on the A features of week 1 (standardised); weeks 2 and 3 assigned to the nearest centre. For each
       room x weekday x period: is the cluster the same as in week 1? Compared with chance (same cluster proportions).
       Also the clusters against the bookings (授業 / 授業以外 / なし), all periods.
   C2  The 21 days clustered (Ward) on their reaction share per link and hour 8-21 h: do weekends, and the same weekday
       of different weeks, fall together?

Output fig_ml_weeks, fig_cluster_weeks (.png/.pdf), t64_ml_numbers.txt, t64_room_periods.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, accuracy_score, roc_curve, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import three_weeks as W
from t46_rooms_all import ROOMS, NO_TRUTH
from common import save

N = W.Notes(os.path.join(W.HERE, "t64_ml_numbers.txt"))
FEAT = ["react", "any", "half", "r_med", "r_max", "r_p90"]
FEAT_JA = {"react": "反応ありの割合", "any": "1本でも反応", "half": "半分以上が反応", "r_med": "SD/T の中央値",
           "r_max": "SD/T の最大", "r_p90": "SD/T の90%点"}
WK = list(W.WEEKS)
BREAKS = [("10:40", "10:50"), ("15:00", "15:10"), ("16:50", "17:00"), ("18:40", "18:50")]
SEED = 0


def pct(x):
    return f"{100 * x:.2f} %"


def room_periods(J, S):
    use = np.where(J["all"])[0]
    links = J["links"][use]
    R = W.rooms_over(list(links))
    v = J["v"][:, use].astype(float) / J["T"][use].astype(float)[None, :]
    lab = J["lab"][:, use]
    d, s = J["d"], J["sec"]
    rows = []
    for f, rooms in ROOMS.items():
        for room, sid in rooms:
            if room in NO_TRUTH:
                continue
            cols = R[room]
            for day in W.CLASS_DAYS:
                for p, (a, b) in W.PERIODS.items():
                    bc, bo = W.booked(S, day, room, W.hm(a), W.hm(b))
                    lb = "授業" if bc >= 0.5 else ("授業以外" if bo >= 0.5 else ("なし" if bc + bo == 0 else "一部"))
                    row = dict(room=room, floor=f, day=day, week=W.week_of(day), dow=W.DOW[day], period=p, links=len(cols),
                               booking=lb)
                    if len(cols):
                        m = (d == day) & (s >= W.hm(a)) & (s + W.WIN <= W.hm(b))
                        q, r = lab[m][:, cols], v[m][:, cols]
                        ok = q >= 0
                        if ok.sum():
                            rr = np.where(ok, r, np.nan)
                            nrx = (q == 2).sum(1)
                            nok = ok.sum(1)
                            row.update(react=(q == 2).sum() / ok.sum(), any=np.mean(nrx > 0),
                                       half=np.mean(nrx >= np.maximum(1, nok / 2)),
                                       r_med=np.nanmedian(np.nanmean(rr, 1)), r_max=np.nanmean(np.nanmax(rr, 1)),
                                       r_p90=np.nanpercentile(rr, 90))
                    rows.append(row)
    return pd.DataFrame(rows), len(links)


NODE_ROOMS = ["5251", "5351", "5451"]
SCOPES = {"all": "all rooms", "node": "rooms with a node inside (5251, 5351, 5451)", "other": "other rooms"}


def task_a(P):
    A = P[P.booking.isin(["授業", "なし"]) & P.react.notna()].copy()
    A["y"] = (A.booking == "授業").astype(int)
    N(f"[A] samples (room x class day x period, class or no booking, radio data): {len(A)}; class {int(A.y.sum())}, "
      f"no booking {int((1 - A.y).sum())}; by week " + ", ".join(f"{w} {int((A.week == w).sum())}" for w in WK))
    N(f"[A] rooms used: {sorted(A.room.unique())}; one model is trained on all these rooms of the training week, "
      "and scored on all rooms, on the rooms with a node inside, and on the other rooms")
    res = {k: {} for k in SCOPES}
    curves = {k: {} for k in SCOPES}
    key = ["room", "dow", "period"]
    for tr in WK:
        Tr = A[A.week == tr]
        sc = StandardScaler().fit(Tr[FEAT])
        lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(Tr[FEAT]), Tr.y)
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, min_samples_leaf=3).fit(Tr[FEAT], Tr.y)
        ths = np.unique(Tr.react)
        th = ths[int(np.argmax([balanced_accuracy_score(Tr.y, (Tr.react > t).astype(int)) for t in ths]))]
        if tr == "w1":
            N("[A] logistic coefficients (standardised, trained on week 1): " + ", ".join(f"{k} {v:+.3f}" for k, v in zip(FEAT, lr.coef_[0])))
            N("[A] random-forest importances (trained on week 1): " + ", ".join(f"{k} {v:.3f}" for k, v in zip(FEAT, rf.feature_importances_)))
            N(f"[A] one-feature threshold on week 1: react > {th:.4f}")
        for te in WK:
            Te = A[A.week == te].copy()
            Te["p_lr"] = lr.predict_proba(sc.transform(Te[FEAT]))[:, 1]
            Te["p_rf"] = rf.predict_proba(Te[FEAT])[:, 1]
            Te = Te.merge(A[A.week == tr][key + ["y"]].rename(columns={"y": "y_tr"}), on=key, how="left")
            for scope in SCOPES:
                X = Te if scope == "all" else Te[Te.room.isin(NODE_ROOMS) == (scope == "node")]
                if len(set(X.y)) < 2:
                    continue
                m = X.y_tr.notna() & (te != tr)
                r = dict(n=len(X), prev=X.y.mean(),
                         auc_lr=roc_auc_score(X.y, X.p_lr), bacc_lr=balanced_accuracy_score(X.y, (X.p_lr >= 0.5).astype(int)),
                         acc_lr=accuracy_score(X.y, (X.p_lr >= 0.5).astype(int)),
                         auc_rf=roc_auc_score(X.y, X.p_rf), bacc_rf=balanced_accuracy_score(X.y, (X.p_rf >= 0.5).astype(int)),
                         bacc_th=balanced_accuracy_score(X.y, (X.react > th).astype(int)),
                         acc_major=max(X.y.mean(), 1 - X.y.mean()),
                         bacc_copy=balanced_accuracy_score(X.y[m], X.y_tr[m].astype(int)) if m.sum() else np.nan,
                         acc_copy=accuracy_score(X.y[m], X.y_tr[m].astype(int)) if m.sum() else np.nan)
                res[scope][(tr, te)] = r
                if tr == "w1" and te != "w1":
                    curves[scope][te] = roc_curve(X.y, X.p_lr)
            if tr == "w1" and te != "w1":
                for room in sorted(Te.room.unique()):
                    X = Te[Te.room == room]
                    if len(set(X.y)) == 2:
                        N(f"[A]     train w1 test {te}, {room}: n {len(X)}, AUC {roc_auc_score(X.y, X.p_lr):.3f}")
    for scope, name in SCOPES.items():
        for (tr, te), r in res[scope].items():
            tag = " (same week = training data)" if tr == te else ""
            N(f"[A] {name}, train {tr} -> test {te}{tag}: n {r['n']}, class share {pct(r['prev'])}; logistic AUC {r['auc_lr']:.3f}, "
              f"balanced accuracy {r['bacc_lr']:.3f}, accuracy {r['acc_lr']:.3f}; random forest AUC {r['auc_rf']:.3f}, balanced accuracy "
              f"{r['bacc_rf']:.3f}; one feature balanced accuracy {r['bacc_th']:.3f}; always the larger class accuracy {r['acc_major']:.3f}; "
              f"copy the timetable (not radio) balanced accuracy {r['bacc_copy']:.3f}, accuracy {r['acc_copy']:.3f}")
    return A, res, curves


def task_b(J):
    use = np.where(J["all"])[0]
    v = np.log(np.maximum(J["v"][:, use].astype(float), 1e-3) / J["T"][use].astype(float)[None, :])
    d, s = J["d"], J["sec"]
    c = s + W.WIN // 2
    brk = np.zeros(len(d), bool)
    for a, b in BREAKS:
        brk |= (c >= W.hm(a)) & (c < W.hm(b))
    cls = np.zeros(len(d), bool)
    for a, b in W.PERIODS.values():
        cls |= (c >= W.hm(a) + 600) & (c < W.hm(b) - 600)
    on = np.isin(d, W.CLASS_DAYS) & (brk | cls)
    X = v[on]
    good = np.isfinite(X).mean(0) > 0.9
    X = X[:, good]
    med = np.nanmedian(X, 0)
    X = np.where(np.isfinite(X), X, med[None, :])
    y = brk[on].astype(int)
    wk = np.array([W.week_of(x) for x in d[on]])
    N(f"[B] windows of class days, break {int(y.sum())}, class time {int((1 - y).sum())}; links used {good.sum()}")
    res = {}
    for tr in WK:
        sc = StandardScaler().fit(X[wk == tr])
        lr = LogisticRegression(class_weight="balanced", max_iter=3000, C=0.1).fit(sc.transform(X[wk == tr]), y[wk == tr])
        for te in WK:
            p = lr.predict_proba(sc.transform(X[wk == te]))[:, 1]
            res[(tr, te)] = roc_auc_score(y[wk == te], p)
            N(f"[B] train {tr} -> test {te}{' (training data)' if tr == te else ''}: AUC {res[(tr, te)]:.3f}, balanced accuracy "
              f"{balanced_accuracy_score(y[wk == te], (p >= 0.5).astype(int)):.3f}")
    # one-number baseline: share of reacting links in the window
    share = (J["lab"][:, use][on] == 2).mean(1)
    for te in WK:
        N(f"[B] baseline, share of reacting links alone, {te}: AUC {roc_auc_score(y[wk == te], share[wk == te]):.3f}")
    return res


def task_c1(P):
    C = P[P.react.notna()].copy()
    tr = C[C.week == "w1"]
    sc = StandardScaler().fit(tr[FEAT])
    km = KMeans(n_clusters=2, n_init=20, random_state=SEED).fit(sc.transform(tr[FEAT]))
    C["cl"] = km.predict(sc.transform(C[FEAT]))
    # name the clusters: the one with the larger mean reaction = "active"
    act = int(np.argmax([C[C.cl == k].react.mean() for k in (0, 1)]))
    C["active"] = (C.cl == act).astype(int)
    N(f"[C1] k-means (k = 2) fitted on week 1 ({len(tr)} room-periods), weeks 2-3 assigned to the nearest centre")
    for w in WK:
        X = C[C.week == w]
        ct = pd.crosstab(X.booking, X.active)
        N(f"[C1] {w}: share in the active cluster by booking: " + ", ".join(
            f"{b} {pct(X[X.booking == b].active.mean())} of {int((X.booking == b).sum())}" for b in ["授業", "授業以外", "なし", "一部"] if (X.booking == b).sum()))
    X = C[C.booking.isin(["授業", "なし"])]
    N(f"[C1] agreement with class / no booking, all weeks: adjusted Rand {adjusted_rand_score(X.booking, X.active):.3f}")
    N("[C1] share in the active cluster by room (all weeks): " + ", ".join(f"{r} {pct(g.active.mean())}" for r, g in C.groupby("room")))
    key = ["room", "dow", "period"]
    base = C[C.week == "w1"][key + ["active"]].rename(columns={"active": "a1"})
    out = {}
    for w in ("w2", "w3"):
        M_ = C[C.week == w].merge(base, on=key)
        same = np.mean(M_.active == M_.a1)
        p1, p2 = M_.a1.mean(), M_.active.mean()
        chance = p1 * p2 + (1 - p1) * (1 - p2)
        rng = np.random.default_rng(SEED)
        perm = [np.mean(rng.permutation(M_.active.values) == M_.a1.values) for _ in range(2000)]
        out[w] = (same, chance, np.percentile(perm, 97.5))
        # a stricter chance: shuffle the clusters only among the periods of the same room (keeps what each room is like)
        within = []
        for _ in range(2000):
            sh = M_.groupby("room").active.transform(lambda x: rng.permutation(x.values))
            within.append(np.mean(sh.values == M_.a1.values))
        N(f"[C1] {w}: same cluster as the same room, weekday and period of week 1: {pct(same)} of {len(M_)}; chance {pct(chance)} "
          f"(97.5 % of shuffles {pct(np.percentile(perm, 97.5))}); shuffled inside each room: mean {pct(np.mean(within))}, "
          f"97.5 % {pct(np.percentile(within, 97.5))}")
        out[w] = (same, chance, np.percentile(perm, 97.5), np.mean(within))
        for b in ("授業", "なし"):
            mm = (M_.booking == b)
            if mm.sum():
                N(f"[C1]   {w}, booking {b} in {w}: same cluster {pct(np.mean(M_.active[mm] == M_.a1[mm]))} of {int(mm.sum())}")
    M3 = C[C.week == "w2"][key + ["active"]].rename(columns={"active": "a2"}).merge(
        C[C.week == "w3"][key + ["active"]].rename(columns={"active": "a3"}), on=key).merge(base, on=key)
    allsame = np.mean((M3.a1 == M3.a2) & (M3.a2 == M3.a3))
    N(f"[C1] all three weeks in the same cluster: {pct(allsame)} of {len(M3)}")
    return C, sc, km, out, allsame


def task_c2(J):
    from scipy.cluster.hierarchy import linkage, dendrogram
    use = np.where(J["all"])[0]
    lab = J["lab"][:, use]
    d, s = J["d"], J["sec"]
    F = []
    for day in W.DAYS:
        row = []
        for h in range(8, 21):
            m = (d == day) & (s >= h * 3600) & (s < (h + 1) * 3600)
            q = lab[m]
            ok = (q >= 0).sum(0)
            row.append(np.where(ok > 0, (q == 2).sum(0) / np.maximum(ok, 1), np.nan))
        F.append(np.concatenate(row))
    F = np.array(F)
    good = np.all(np.isfinite(F), 0)
    F = F[:, good]
    Z = linkage(F, method="ward")
    from scipy.cluster.hierarchy import fcluster
    for k in (2, 3, 5):
        cl = fcluster(Z, k, criterion="maxclust")
        N(f"[C2] days in {k} clusters (Ward, reaction share per link and hour 8-21 h): " +
          "; ".join(f"{c}: " + " ".join(W.label_day(x) for x, cc in zip(W.DAYS, cl) if cc == c) for c in sorted(set(cl))))
    return Z


def figures(res, curves, resb, C, out, allsame, Z):
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram
    import t29_map as M
    M._font()
    ja = {"w1": "第1週", "w2": "第2週", "w3": "第3週"}
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3)
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0:2]),
          fig.add_subplot(gs[1, 2])]

    def matrix(a_, get, title):
        Mx = np.array([[get(tr, te) for te in WK] for tr in WK])
        a_.imshow(Mx, cmap="Blues", vmin=0.5, vmax=1)
        for i in range(3):
            for j in range(3):
                a_.text(j, i, f"{Mx[i, j]:.3f}", ha="center", va="center", fontsize=12, color="white" if Mx[i, j] > 0.8 else "#222222")
                if i == j:
                    a_.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#9ca3af", lw=1.5, ls="--"))
        a_.set_xticks(range(3)); a_.set_xticklabels([ja[w] for w in WK])
        a_.set_yticks(range(3)); a_.set_yticklabels([ja[w] for w in WK])
        a_.set_xlabel("テストした週"); a_.set_ylabel("学習した週")
        a_.set_title(title, fontsize=12, loc="left")

    matrix(ax[0], lambda tr, te: res["node"][(tr, te)]["auc_lr"], "部屋に授業があるか（AUC）\n中にノードがある3部屋")
    matrix(ax[1], lambda tr, te: res["all"][(tr, te)]["auc_lr"], "部屋に授業があるか（AUC）\n9部屋すべて")
    for (scope, te), col, ls in ((("node", "w2"), "#d0632b", "-"), (("node", "w3"), "#3f8f4f", "-"),
                                 (("other", "w2"), "#d0632b", ":"), (("other", "w3"), "#3f8f4f", ":")):
        fpr, tpr, _ = curves[scope][te]
        nm = "ノードのある3部屋" if scope == "node" else "ほかの6部屋"
        ax[2].plot(fpr, tpr, color=col, lw=2, ls=ls, label=f"{nm}・{ja[te]}（AUC {res[scope][('w1', te)]['auc_lr']:.3f}）")
    ax[2].plot([0, 1], [0, 1], color="#555555", lw=0.8, ls="--")
    ax[2].set_xlabel("授業のない時限を「授業」とした割合")
    ax[2].set_ylabel("授業のある時限を当てた割合")
    ax[2].set_title("第1週で学習してテスト（ロジスティック回帰）", fontsize=12, loc="left")
    ax[2].legend(frameon=False, fontsize=8.5, loc="lower right")
    names = ["ロジスティック回帰", "ランダムフォレスト", "1つの値（反応の割合）", "時間割を写す（電波でない）", "多いほうにそろえる"]
    groups = [("node", "w2"), ("node", "w3"), ("other", "w2"), ("other", "w3")]
    cols = {("node", "w2"): "#d0632b", ("node", "w3"): "#3f8f4f", ("other", "w2"): "#f2b48f", ("other", "w3"): "#a8d5b0"}
    x = np.arange(len(names))
    wb = 0.2
    for k, g in enumerate(groups):
        r = res[g[0]][("w1", g[1])]
        vals = [r["bacc_lr"], r["bacc_rf"], r["bacc_th"], r["bacc_copy"], 0.5]
        lab = ("ノードのある3部屋" if g[0] == "node" else "ほかの6部屋") + "・" + ja[g[1]]
        ax[3].bar(x + (k - 1.5) * wb, vals, wb, color=cols[g], label=lab)
        for xi, vi in zip(x + (k - 1.5) * wb, vals):
            ax[3].text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8)
    ax[3].set_xticks(x); ax[3].set_xticklabels(names, fontsize=10)
    ax[3].set_ylim(0.4, 1.16)
    ax[3].set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax[3].set_ylabel("バランス正解率")
    ax[3].set_title("第1週で学習したときの正解率（授業があるか）", fontsize=12, loc="left")
    ax[3].legend(frameon=False, fontsize=9.5, ncol=4, loc="upper left")
    matrix(ax[4], lambda tr, te: resb[(tr, te)], "休み時間か授業中か（AUC）\n建物全体の窓")
    for a_ in (ax[2], ax[3]):
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s in zip(ax, "abcde"):
        a_.text(-0.1 if a_ is not ax[3] else -0.05, 1.12, f"({s})", transform=a_.transAxes, fontsize=12)
    save(fig, "fig_ml_weeks")

    fig, ax = plt.subplots(1, 3, figsize=(20, 5.6), gridspec_kw=dict(width_ratios=[1, 0.8, 1.5]))
    cols = {"授業": "#d0632b", "授業以外": "#7a3b9c", "なし": "#2a6fb0", "一部": "#9ca3af"}
    for b in ("なし", "一部", "授業以外", "授業"):
        X = C[C.booking == b]
        ax[0].scatter(X.react * 100, X.r_max, s=10, color=cols[b], alpha=0.55, lw=0, label=b if b != "一部" else "一部だけ予約")
    for k in (0, 1):
        X = C[C.active == k]
        ax[0].scatter([], [], marker="o" if k else "x", color="#222222")
    ax[0].set_xlabel("反応ありの割合（%）")
    ax[0].set_ylabel("SD/T の最大（窓の平均）")
    ax[0].set_title("部屋×時限（3週）と予約", fontsize=12, loc="left")
    ax[0].legend(frameon=False, fontsize=9, markerscale=2)
    xs = np.arange(2)
    wb = 0.26
    for k, (idx, col, lab) in enumerate(((0, "#d0632b", "同じクラスタに入った"), (3, "#7a3b9c", "偶然（部屋ごとに混ぜた）"),
                                         (1, "#9ca3af", "偶然（全部混ぜた）"))):
        vals = [out["w2"][idx] * 100, out["w3"][idx] * 100]
        ax[1].bar(xs + (k - 1) * wb, vals, wb, color=col, label=lab)
        for xi, vi in zip(xs + (k - 1) * wb, vals):
            ax[1].text(xi, vi + 1, f"{vi:.1f}", ha="center", fontsize=8.5)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(["第2週", "第3週"])
    ax[1].set_ylim(0, 125)
    ax[1].set_yticks([0, 20, 40, 60, 80, 100])
    ax[1].set_ylabel("第1週の同じ部屋・曜日・時限と\n同じクラスタに入った割合（%）")
    ax[1].legend(frameon=False, fontsize=8.5, loc="upper center", ncol=1)
    ax[1].set_title("クラスタ（第1週でつくる）", fontsize=12, loc="left")
    dendrogram(Z, labels=[W.label_day(x) for x in W.DAYS], ax=ax[2], leaf_rotation=70, leaf_font_size=9, color_threshold=0.7 * Z[:, 2].max(),
               above_threshold_color="#9ca3af")
    for t in ax[2].get_xticklabels():
        if W.DOW.get("2026-" + t.get_text()[:5].replace("/", "-")) in ("土", "日"):
            t.set_color("#2a6fb0")
    ax[2].set_title("日のクラスタ（リンク×時間の反応の割合、8〜21時）", fontsize=12, loc="left")
    ax[2].set_ylabel("距離（ウォード法）")
    for a_ in ax:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    for a_, s in zip(ax, "abc"):
        a_.text(-0.1, 1.05, f"({s})", transform=a_.transAxes, fontsize=12)
    fig.tight_layout()
    save(fig, "fig_cluster_weeks")


def main():
    J = W.judgement()
    S = W.schedule()
    P, nl = room_periods(J, S)
    N(f"[data] links usable in all three weeks {nl}; room-periods {len(P)}, with radio data {int(P.react.notna().sum())}; "
      "rooms with no link over them among these: " + ", ".join(sorted(P[P.links == 0].room.unique())) +
      "; links over each room: " + ", ".join(f"{r} {int(g.links.iloc[0])}" for r, g in P.groupby("room")))
    N("[data] bookings (all room-periods): " + ", ".join(f"{k} {v}" for k, v in P.booking.value_counts().items()))
    P.to_csv(os.path.join(W.HERE, "t64_room_periods.csv"), index=False, float_format="%.4f")
    A, res, curves = task_a(P)
    resb = task_b(J)
    C, sc, km, out, allsame = task_c1(P)
    Z = task_c2(J)
    figures(res, curves, resb, C, out, allsame, Z)
    N.save()


if __name__ == "__main__":
    main()
