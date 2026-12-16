"""
t59: the use of the rooms against the judgement, splitting classes from other bookings and the time in class from the
breaks. RSSI sheet only, three weeks (11/21-12/11), judgement of three_weeks.py (links usable in that week). The two-week
version is in old_versions/two_weeks_analysis/.

For each of the 12 rooms (13 of the reservation screens without 5271, as t46) and each window of the class days, the
window is placed by its centre c (start + 288 s):
  time   class (inside a period 1-6, more than 10 min from its start and end), edge (first or last 10 min of a period),
         break (10:40-10:50, 15:00-15:10, 16:50-17:00, 18:40-18:50), lunch (12:30-13:20)
  room   授業 / 授業以外 / なし at c (a class wins when both)
The value is the share of "reaction" among the windows of the links that pass over the room (t46), pooled over rooms.
Breaks are also split by whether the room had a class just before or just after the break.
Expected numbers of people are a hypothesis (no enrolment numbers are in the data):
  授業 = the students who take the class (tens), 授業以外 = a seminar, a club, a meeting (a few to some tens), なし = none
  booked (the room may still be used without a booking).

Output fig_room_use (.png/.pdf), t59_room_use_numbers.txt, t59_room_use.csv
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
from common import save

N = W.Notes(os.path.join(W.HERE, "t59_room_use_numbers.txt"))
BREAKS = [("10:40", "10:50"), ("15:00", "15:10"), ("16:50", "17:00"), ("18:40", "18:50")]
ROOMS = [r for r in W.ROOMS13 if r != "5271"]
NODE_ROOMS = ["5251", "5351", "5451"]


def pct(x):
    return f"{100 * x:.2f} %" if np.isfinite(x) else "-"


def kind_of(c):
    k = np.full(len(c), "outside", dtype=object)
    for a, b in W.PERIODS.values():
        a, b = W.hm(a), W.hm(b)
        k[(c >= a) & (c < b)] = "edge"
        k[(c >= a + 600) & (c < b - 600)] = "class"
    for a, b in BREAKS:
        k[(c >= W.hm(a)) & (c < W.hm(b))] = "break"
    k[(c >= W.hm("12:30")) & (c < W.hm("13:20"))] = "lunch"
    return k


def minute_status(S, day, room):
    a = np.zeros(1441, np.int8)
    for x in S[(S.date == day) & (S.room == room)].itertuples():
        m0, m1 = x.a // 60, min(1440, -(-x.b // 60))
        if x.cls:
            a[m0:m1] = 1
        else:
            a[m0:m1] = np.where(a[m0:m1] == 1, 1, 2)
    return a


def main():
    J = W.judgement()
    S = W.schedule()
    links = list(J["links"])
    R = W.rooms_over(links)
    d, s = J["d"], J["sec"]
    c = s + W.WIN // 2
    kind = kind_of(c)
    rows = []
    for room in ROOMS:
        for wk, days in W.WEEKS.items():
            days, use = days[2:], J[f"use_{wk}"]
            cols = [i for i in R[room] if use[i]]
            q = J["lab"][:, cols]
            re, ok = (q == 2).sum(1), (q >= 0).sum(1)
            for day in days:
                st = minute_status(S, day, room)
                m = d == day
                stat = st[np.minimum(c[m] // 60, 1440)]
                # class just before / after each break
                prev_next = {}
                for a, b in BREAKS:
                    prev_next[a] = (st[W.hm(a) // 60 - 1] == 1) or (st[W.hm(b) // 60] == 1)
                bk = np.array([next((prev_next[a] for a, b in BREAKS if W.hm(a) <= x < W.hm(b)), False) for x in c[m]])
                df = pd.DataFrame(dict(room=room, week=wk, day=day, kind=kind[m], status=stat, break_class=bk,
                                       react=re[m], ok=ok[m]))
                rows.append(df[df.kind != "outside"])
    A = pd.concat(rows, ignore_index=True)
    A["status"] = A.status.map({0: "なし", 1: "授業", 2: "授業以外"})
    A["node_room"] = A.room.isin(NODE_ROOMS)

    def share(X):
        return X.react.sum() / X.ok.sum() if X.ok.sum() else np.nan

    out = []
    for scope, X in (("12 rooms", A), ("3 rooms with a node inside", A[A.node_room]), ("9 rooms without a node", A[~A.node_room])):
        for wk in ("w1", "w2", "w3", "all"):
            Y = X if wk == "all" else X[X.week == wk]
            line = []
            for k in ("class", "edge"):
                for st in ("授業", "授業以外", "なし"):
                    Z = Y[(Y.kind == k) & (Y.status == st)]
                    v = share(Z)
                    out.append(dict(scope=scope, week=wk, time=k, status=st, share=v, windows=int(Z.ok.sum())))
                    line.append(f"{k}/{st} {pct(v)}")
            for bc in (True, False):
                Z = Y[(Y.kind == "break") & (Y.break_class == bc)]
                v = share(Z)
                out.append(dict(scope=scope, week=wk, time="break", status="授業の前後" if bc else "前後に授業なし", share=v, windows=int(Z.ok.sum())))
                line.append(f"break/{'class before or after' if bc else 'no class before or after'} {pct(v)}")
            Z = Y[Y.kind == "lunch"]
            out.append(dict(scope=scope, week=wk, time="lunch", status="", share=share(Z), windows=int(Z.ok.sum())))
            line.append(f"lunch {pct(share(Z))}")
            N(f"[{scope}] {wk}: " + ", ".join(line))
    O = pd.DataFrame(out)
    O.to_csv(os.path.join(W.HERE, "t59_room_use.csv"), index=False, float_format="%.4f")
    # per room (all three weeks), class time only
    for room in ROOMS:
        X = A[(A.room == room) & (A.kind == "class")]
        N(f"[room] {room}: class time, 授業 {pct(share(X[X.status == '授業']))}, 授業以外 {pct(share(X[X.status == '授業以外']))}, "
          f"なし {pct(share(X[X.status == 'なし']))}; breaks with a class before or after {pct(share(A[(A.room == room) & (A.kind == 'break') & A.break_class]))}, "
          f"without {pct(share(A[(A.room == room) & (A.kind == 'break') & ~A.break_class]))}")
    # how much time of each kind there was (room x minutes) in the node rooms
    X = A[A.node_room & (A.kind == "class")]
    N("[time] node rooms, class-time windows by status (window x link counts): " +
      ", ".join(f"{st} {int(X[X.status == st].ok.sum())}" for st in ("授業", "授業以外", "なし")))
    figure(O)
    N.save()


def figure(O):
    import matplotlib.pyplot as plt
    import t29_map as M
    M._font()
    fig, ax = plt.subplots(1, 2, figsize=(19, 6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    groups = [("class", "授業"), ("class", "授業以外"), ("class", "なし"), ("edge", "授業"), ("edge", "なし"),
              ("break", "授業の前後"), ("break", "前後に授業なし"), ("lunch", "")]
    names = ["授業中\n授業", "授業中\n授業以外", "授業中\n予約なし", "始め・終わり\n10 分 授業", "始め・終わり\n10 分 予約なし",
             "休み時間\n授業の前後", "休み時間\n前後に授業なし", "昼休み"]
    x = np.arange(len(groups))
    for a_, scope, title in ((ax[0], "3 rooms with a node inside", "中にノードがある 3 部屋（5251・5351・5451）"),
                             (ax[1], "9 rooms without a node", "ほかの 9 部屋")):
        w = 0.27
        for i, (wk, col, lab) in enumerate((("w1", "#2a6fb0", "第 1 週"), ("w2", "#d0632b", "第 2 週"), ("w3", "#3f8f4f", "第 3 週"))):
            v = []
            for t_, st in groups:
                r = O[(O.scope == scope) & (O.week == wk) & (O.time == t_) & (O.status == st)]
                v.append(r.share.iloc[0] * 100 if len(r) and np.isfinite(r.share.iloc[0]) else np.nan)
            a_.bar(x + (i - 1) * w, v, w, color=col, label=lab)
            for xi, vi in zip(x + (i - 1) * w, v):
                if np.isfinite(vi):
                    a_.text(xi, vi + 0.4, f"{vi:.1f}", ha="center", fontsize=6.5)
        a_.set_xticks(x)
        a_.set_xticklabels(names, fontsize=8.5)
        a_.set_ylabel("「反応あり」の割合（%）")
        a_.set_title(title, fontsize=11.5, loc="left")
        a_.legend(frameon=False, fontsize=9.5)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "fig_room_use")


if __name__ == "__main__":
    main()
