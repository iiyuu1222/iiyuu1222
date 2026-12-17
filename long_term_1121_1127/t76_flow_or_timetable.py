"""
t76: can a room WITHOUT a node really be read from people moving in the corridor (idea 1)? Or does the model only learn
the timetable: "when the rooms we CAN see (the 3 rooms with a node) have a class, this room often has one too"?

Rooms without a node (9), two weeks to train (1+2 -> 3, 1+3 -> 2, 2+3 -> 1), within-period AUC (only class and
no-booking periods of the same period number are compared, so the time of day cannot help) and the pair test of t75
(moments where only this room or only another room on its floor has a class).
  timetable, 3 node rooms   no radio: the TRUE bookings of the 3 rooms with a node in the same period (what the radio
                            can see well) -> logistic regression. If this is as good as the radio, the radio may only
                            be reading those rooms.
  timetable, 11 rooms       no radio: the true bookings of all 11 other rooms (an upper bound of the timetable route)
  radio, all links          t70 (148 links x sd, lev, brk)
  radio, no classroom node  the same without every link that has a node inside a classroom (9, 13, 16) at either end:
                            the 3 rooms with a node can no longer be seen directly
  radio, breaks only        only the break values of the links without a classroom node (people going in and out)
Logistic regression L2, C = 0.05, balanced, as t70; nothing tuned on the test.

Output fig_flow_or_timetable (.png/.pdf), t76_flow_or_timetable_numbers.txt, t76_flow_or_timetable.csv
"""
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import three_weeks as W
import t70_room_all_links as T70
import t72_room_01 as T72
from common import save

warnings.filterwarnings("ignore")
N = W.Notes(os.path.join(W.HERE, "t76_flow_or_timetable_numbers.txt"))
ROOMS, NODE_ROOMS = T70.ROOMS, T70.NODE_ROOMS
OTHER = [r for r in ROOMS if r not in NODE_ROOMS]
SCHEMES = [s for s in T70.SCHEMES if len(s[0]) == 2]
CLASSROOM_NODES = {9, 13, 16}
METHODS = ["timetable, 3 node rooms", "timetable, 11 rooms", "radio, all links", "radio, no classroom node", "radio, breaks only"]
NAMES = {"timetable, 3 node rooms": "電波なし：ノードのある3部屋の本当の予約から",
         "timetable, 11 rooms": "電波なし：ほかの11部屋の本当の予約から",
         "radio, all links": "電波：全リンク（t70）",
         "radio, no classroom node": "電波：教室の中のノードを使わない",
         "radio, breaks only": "電波：教室の中のノードを使わない・休み時間だけ"}


def pct(x):
    return f"{100 * x:.2f} %"


def lr_prob(A, y, B):
    if len(set(y)) < 2:
        return np.full(len(B), float(y[0]))
    m = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(A, y)
    return m.predict_proba(B)[:, 1]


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
    return num / den if den else np.nan, den


def main():
    J = W.judgement()
    t, X = W.data()
    S = W.schedule()
    meta, F, names = T70.period_features(J, X)
    Y = T70.labels(S, meta)
    n = len(names) // 3
    links = [nm.split(":")[1] for nm in names[:n]]
    clean = [i for i, l in enumerate(links) if not CLASSROOM_NODES & {int(x) for x in l.split("-")}]
    N(f"links without a classroom node at either end: {len(clean)} of {n}")
    cols = {"radio, all links": list(range(3 * n)),
            "radio, no classroom node": clean + [n + i for i in clean] + [2 * n + i for i in clean],
            "radio, breaks only": [2 * n + i for i in clean]}
    per = meta.period.values
    rows = []
    for train, test in SCHEMES:
        trm, tem = meta.week.isin(train).values, (meta.week == test).values
        for room in OTHER:
            y = Y[room]
            tr = trm & (y >= 0)
            te_ok = y[tem] >= 0
            yt = y[tem][te_ok]
            if len(set(yt)) < 2:
                continue
            scores = {}
            for key, rs in (("timetable, 3 node rooms", NODE_ROOMS), ("timetable, 11 rooms", [r for r in ROOMS if r != room])):
                B = np.c_[[(Y[r] == 1).astype(float) for r in rs]].T
                scores[key] = lr_prob(B[tr], y[tr], B[tem])
            for key, c in cols.items():
                scores[key] = T72.radio_prob(F[tr][:, c], y[tr], F[tem][:, c])
            same_floor = [b for b in ROOMS if b != room and b[1] == room[1]]
            for key, sc in scores.items():
                w = T70.within(yt, sc[te_ok], per[tem][te_ok])
                ps, npairs = pair_share(sc, y[tem], same_floor, Y, tem, per[tem])
                rows.append(dict(test=test, room=room, method=key, within_auc=w, pair_share=ps, pair_n=npairs))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(W.HERE, "t76_flow_or_timetable.csv"), index=False, float_format="%.4f")
    for k in METHODS:
        z = R[R.method == k]
        wt = (z.pair_share * z.pair_n).sum() / z.pair_n.sum()
        N(f"rooms without a node, two weeks: {k}: within-period AUC {z.within_auc.mean():.3f} "
          f"({int((z.within_auc >= 0.7).sum())} of {z.within_auc.notna().sum()} room-tests >= 0.7); "
          f"only this room or only another room on its floor has a class: this room scored higher in {pct(wt)}")
    for room in OTHER:
        z = R[R.room == room]
        N(f"  {room}: " + ", ".join(f"{k} {z[z.method == k].within_auc.mean():.3f}" for k in METHODS))
    figure(R)
    N.save()


def figure(R=None):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    if R is None:
        R = pd.read_csv(os.path.join(W.HERE, "t76_flow_or_timetable.csv"), dtype={"room": str})
    cols = {"timetable, 3 node rooms": "#d9d9d9", "timetable, 11 rooms": "#9aa4b1", "radio, all links": "#d0632b",
            "radio, no classroom node": "#2f6db3", "radio, breaks only": "#6f9fd8"}
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.4))
    for a_, metric, title, ylab in ((ax[0], "within_auc", "同じ時限どうしの AUC（時間帯の助けなし）", "AUC"),
                                    (ax[1], "pair_share", "同じ時刻に「この部屋だけ授業」と「同じ階の別の部屋だけ授業」を\n見分けた割合", "見分けた割合（%）")):
        v = []
        for k in METHODS:
            z = R[R.method == k]
            v.append(z.within_auc.mean() if metric == "within_auc" else (z.pair_share * z.pair_n).sum() / z.pair_n.sum())
        xs = np.arange(len(METHODS))
        a_.bar(xs, v, 0.65, color=[cols[k] for k in METHODS])
        for x_, v_ in zip(xs, v):
            a_.text(x_, v_ + 0.01, f"{v_:.2f}" if metric == "within_auc" else f"{100 * v_:.0f}", ha="center", fontsize=10)
        a_.axhline(0.5, color="#111111", lw=1.2, ls="--")
        a_.set_xticks(xs)
        a_.set_xticklabels(["電波なし\nノードのある\n3部屋の予約から", "電波なし\nほかの11部屋の\n予約から", "電波\n全リンク",
                            "電波\n教室の中の\nノードなし", "電波\n教室の中のノードなし\n休み時間だけ"], fontsize=9.5)
        a_.set_ylim(0.3, 1.0)
        if metric == "pair_share":
            a_.set_yticks(np.arange(0.3, 1.01, 0.1)); a_.set_yticklabels([f"{int(round(100 * t))}" for t in np.arange(0.3, 1.01, 0.1)])
        a_.set_ylabel(ylab)
        a_.set_title(title, fontsize=11.5, loc="left")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.suptitle("ノードのない9部屋（2週で学習、3テスト）。破線＝見分けられない", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "fig_flow_or_timetable")


if __name__ == "__main__":
    import sys
    if "--figure" in sys.argv:
        figure()
    else:
        main()
