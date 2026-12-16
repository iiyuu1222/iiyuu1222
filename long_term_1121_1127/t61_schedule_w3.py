"""
t61: week-3 room schedule (2026-12-05 .. 12-11) and the later days the user gave (12/12-12/14, 12/18-12/26; 12/15-12/17
were not in the screens), 13 rooms on floors 2-4.

Input   t61_room_schedule_w3.csv, t61_room_schedule_later.csv  transcribed by hand from the facility-reservation screens
        (2026-12-16), same columns as t45/t52: date, room, start, end, colour on the screen, use (no course titles,
        no names). t45_room_schedule.csv (week 1) and t52_room_schedule_w2.csv (week 2) for comparison.
Output  t61_schedule_w3_numbers.txt
Colours: 水色 = class (システム理工学部), 黄 = class (デザイン工学部), 橙 = class (大学院), 濃い青 = confirmed booking,
点線 = not yet confirmed. Bars that end at a non-period time were read off the screen (scale about 71 px per hour on
the 2.5x crops, checked on the period headers).
"""
import os

import pandas as pd

import t52_schedule_w2 as T52

HERE = os.path.dirname(os.path.abspath(__file__))
LINES = []


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def main():
    W1, W2 = T52.load("t45_room_schedule.csv"), T52.load("t52_room_schedule_w2.csv")
    W3, LT = T52.load("t61_room_schedule_w3.csv"), T52.load("t61_room_schedule_later.csv")
    note("t61: week-3 room schedule (12/05-12/11) and later days, 13 rooms on floors 2-4")
    note("")
    for name, S in (("week 3", W3), ("later days", LT)):
        c = S.groupby(["color", "use"]).size()
        note(f"{name}: entries {len(S)}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in c.items()))
        bad = []
        for (d, r), X in S.groupby(["date", "room"]):
            X = X.sort_values("a")
            for p, q in zip(X.itertuples(), X.iloc[1:].itertuples()):
                if q.a < p.b:
                    bad.append(f"{d} {r} {p.start}-{p.end} / {q.start}-{q.end}")
        note(f"  overlapping entries in one room: {len(bad)} " + "; ".join(bad))
    note("")
    note("weekend daytime 9:00-18:40: booked room-minutes of 13 x 580")
    for S, days in ((W3, ["2026-12-05", "2026-12-06"]), (LT, ["2026-12-12", "2026-12-13", "2026-12-19", "2026-12-20", "2026-12-26"])):
        for d in days:
            m, rooms = T52.daytime_minutes(S, d)
            note(f"  {d}: {m} min ({100 * m / (13 * 580):.2f} %), rooms with a booking {len(rooms)}: " + " ".join(sorted(rooms)))
    note("")
    note("weekday periods 1-5 booked (>= half the period), 13 rooms x 5 periods = 65 per day")
    B3, BL = T52.booked_periods(W3), T52.booked_periods(LT)
    for S, B, days in ((W3, B3, ["2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]),
                       (LT, BL, ["2026-12-14", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"])):
        for d in days:
            n = sum(v for (dd, r, p), v in B.items() if dd == d)
            note(f"  {d} ({pd.Timestamp(d).day_name()[:3]}): {n}")
    note("")
    B1, B2 = T52.booked_periods(W1), T52.booked_periods(W2)
    for name, BA, d0 in (("week 1", B1, "2026-11-23"), ("week 2", B2, "2026-11-30")):
        same = diff = 0
        lst = []
        for k in range(5):
            da = (pd.Timestamp(d0) + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
            db = (pd.Timestamp("2026-12-07") + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
            for r in T52.ROOMS:
                for p in T52.PER:
                    a, b = BA[(da, r, p)], B3[(db, r, p)]
                    if a == b:
                        same += 1
                    else:
                        diff += 1
                        lst.append(f"{db[5:]} {r} {p} ({'only ' + name if a else 'only week 3'})")
        note(f"same weekday, room and period, {name} vs week 3 (325): same {same}, different {diff}")
        note("  " + ", ".join(lst))
    open(os.path.join(HERE, "t61_schedule_w3_numbers.txt"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
