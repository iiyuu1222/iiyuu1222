"""
t63: the 13-room figure (per period 1-6限 and day: share of "reaction" among the windows of the links that pass over the
room; solid box = class, dashed box = other booking) for each of the THREE weeks, with the judgement of three_weeks.py
(T from the daytime of the six weekend days 11/21, 11/22, 11/28, 11/29, 12/05, 12/06; links usable in that week).
The drawing and the table are those of t53 (its functions are used with the three weeks put in). The two-week version
of the figures is kept in old_versions/two_weeks_analysis/.

Output fig_sched_rooms_all_w1 / _w2 / _w3 (.png/.pdf), t63_three_weeks_rooms.csv, t63_three_weeks_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t53_two_weeks_rooms as T53

NAMES = ["土", "日", "月", "火", "水", "木", "金"]


def main():
    J = W.judgement()
    T53.WEEKS = {w: dict(days=days, names=NAMES if w != "w1" else ["土", "日", "月・祝", "火", "水", "木", "金"],
                         sched=W.SCHED[w]) for w, days in W.WEEKS.items()}
    J = dict(J)
    J["use"] = {w: list(J["links"][J[f"use_{w}"]]) for w in W.WEEKS}
    T53.LINES.clear()
    T53.note(f"[links] usable week 1 {int(J['use_w1'].sum())}, week 2 {int(J['use_w2'].sum())}, week 3 {int(J['use_w3'].sum())}, "
             f"all three {int(J['all'].sum())}, any {len(J['links'])}")
    T53.note("[T] from the daytime 9:00-18:40 of the six weekend days; a weekend day judged with the other five")
    P = J["P_day"].astype(float)
    T = J["T"].astype(float)
    top = np.nanargmax(np.where(np.isfinite(P), P, -1), axis=0)
    T53.note("[T] 99th percentile of each weekend day alone / T, median over links: " +
             ", ".join(f"{d[5:]} {np.nanmedian(P[i] / T):.3f}" for i, d in enumerate(W.WEEKEND)) +
             "; links whose largest day is: " + ", ".join(f"{d[5:]} {(top == i).sum()}" for i, d in enumerate(W.WEEKEND)))
    out = []
    for w in W.WEEKS:
        R, info = T53.table(J, w)
        R = T53.summary(R, w, info)
        T53.figure(R, info, w)
        out.append(R)
    pd.concat(out).to_csv(os.path.join(W.HERE, "t63_three_weeks_rooms.csv"), index=False, float_format="%.4f")
    open(os.path.join(W.HERE, "t63_three_weeks_numbers.txt"), "w", encoding="utf-8").write("\n".join(T53.LINES) + "\n")


if __name__ == "__main__":
    main()
