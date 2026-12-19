"""
t99: the figure fig_sched_rooms_all (t46: 12 rooms, per day and period 1-6限 the share of "reaction" among the windows
of the links that pass over the room, a black box = the room was booked for at least half of the period) made for
each of the three weeks in the same form. Judgement of three_weeks.py (one T per link from the daytime 9:00-18:40 of
the six weekend days 11/21, 11/22, 11/28, 11/29, 12/05, 12/06; a weekend day judged with the other five; links usable
in that week). Unlike t63 (fig_sched_rooms_all_w1..w3) every booked period, class or other, gets the same solid box,
as in t46. The numbers are those of t63 (t63_three_weeks_rooms.csv).

Output fig_sched_rooms_week1 / _week2 / _week3 (.png/.pdf)
"""
import numpy as np

import three_weeks as W
import t53_two_weeks_rooms as T53

NAMES = ["土", "日", "月", "火", "水", "木", "金"]


def main():
    J = dict(W.judgement())
    T53.WEEKS = {w: dict(days=days, names=NAMES if w != "w1" else ["土", "日", "月・祝", "火", "水", "木", "金"],
                         sched=W.SCHED[w]) for w, days in W.WEEKS.items()}
    J["use"] = {w: list(J["links"][J[f"use_{w}"]]) for w in W.WEEKS}
    for k, w in enumerate(W.WEEKS, 1):
        R, info = T53.table(J, w)
        R = T53.summary(R, w, info)
        T53.figure(R, info, w, name=f"fig_sched_rooms_week{k}", dashed=False)
        print(w, "booked periods", int((R.kind != "なし").sum()), "rooms", R.room.nunique())


if __name__ == "__main__":
    main()
