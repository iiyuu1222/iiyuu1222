"""
t52: week-2 room schedule (2026-11-28 .. 12-04), floors 2-4, 13 rooms.

Input   t52_room_schedule_w2.csv   transcribed by hand from the facility-reservation screens the user gave
                                   (2026-12-15), same columns as t45_room_schedule.csv:
                                   date, room, start, end, colour on the screen, use (no course titles).
        t45_room_schedule.csv      week 1, for comparison.
Output  t52_schedule_w2_numbers.txt
Colours (legend of the screen): 水色 = class of システム理工学部, 黄 = class of デザイン工学部,
        橙 = class of 大学院工学研究科, 濃い青 = confirmed reservation, 点線 = reservation not yet confirmed.
A booking that runs past midnight is split per day (24:00 / 00:00). On 11/29 the bars reach the right
edge of the screen (23:00), so 23:00 is written as their end.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOMS = ["5241", "5242", "5251", "5261", "5262", "5271", "5274",
         "5341", "5342", "5351", "5374", "5441", "5451"]
PER = {"1限": ("09:00", "10:40"), "2限": ("10:50", "12:30"), "3限": ("13:20", "15:00"),
       "4限": ("15:10", "16:50"), "5限": ("17:00", "18:40")}


def hm(s):
    return int(s[:2]) * 60 + int(s[3:5])


def load(name):
    S = pd.read_csv(os.path.join(HERE, name), dtype=str)
    S["a"], S["b"] = S.start.map(hm), S.end.map(hm)
    return S


def booked_periods(S):
    """(date, room, period) -> booked if a booking covers at least half of the period"""
    out = {}
    for d in sorted(S.date.unique()):
        for r in ROOMS:
            X = S[(S.date == d) & (S.room == r)]
            for p, (s, e) in PER.items():
                a, b = hm(s), hm(e)
                ov = sum(max(0, min(b, x.b) - max(a, x.a)) for x in X.itertuples())
                out[(d, r, p)] = ov >= (b - a) / 2
    return out


def daytime_minutes(S, d, a=hm("09:00"), b=hm("18:40")):
    """booked room-minutes inside 9:00-18:40 of day d, and rooms with any booking"""
    X = S[S.date == d]
    tot, rooms = 0, set()
    for r in ROOMS:
        cover = [0] * (b - a)
        for x in X[X.room == r].itertuples():
            for t in range(max(a, x.a), min(b, x.b)):
                cover[t - a] = 1
        if sum(cover):
            rooms.add(r)
        tot += sum(cover)
    return tot, rooms


def main():
    W1, W2 = load("t45_room_schedule.csv"), load("t52_room_schedule_w2.csv")
    L = []
    L.append("t52: week-2 room schedule (11/28-12/04), 13 rooms on floors 2-4")
    L.append("")
    L.append(f"entries: week 1 {len(W1)}, week 2 {len(W2)}")
    for name, S in [("week 1", W1), ("week 2", W2)]:
        c = S.groupby(["color", "use"]).size()
        L.append(f"  {name}: " + ", ".join(f"{k[0]}/{k[1]} {v}" for k, v in c.items()))
    # overlaps inside a room
    bad = []
    for (d, r), X in W2.groupby(["date", "room"]):
        X = X.sort_values("a")
        for p, q in zip(X.itertuples(), X.iloc[1:].itertuples()):
            if q.a < p.b:
                bad.append(f"{d} {r} {p.start}-{p.end} / {q.start}-{q.end}")
    L.append(f"overlapping entries in one room (week 2): {len(bad)} " + "; ".join(bad))
    L.append("")
    L.append("weekend daytime 9:00-18:40 (the time used for T): booked room-minutes of 13 x 580")
    for d in ["2026-11-21", "2026-11-22", "2026-11-28", "2026-11-29"]:
        S = W1 if d < "2026-11-28" else W2
        m, rooms = daytime_minutes(S, d)
        L.append(f"  {d}: {m} min ({100 * m / (13 * 580):.1f} %), rooms with a booking {len(rooms)}: "
                 + " ".join(sorted(rooms)))
    L.append("")
    L.append("weekday periods 1-5 booked (>= half the period), 13 rooms x 5 periods = 65 per day")
    B1, B2 = booked_periods(W1), booked_periods(W2)
    for S, B in [(W1, B1), (W2, B2)]:
        for d in sorted(S.date.unique()):
            if pd.Timestamp(d).dayofweek < 5:
                n = sum(v for (dd, r, p), v in B.items() if dd == d)
                L.append(f"  {d} ({pd.Timestamp(d).day_name()[:3]}): {n}")
    L.append("")
    L.append("same weekday, same room, same period: week 1 vs week 2 (weekdays, 13 x 5 x 5 = 325)")
    same = diff = 0
    only1, only2 = [], []
    for k in range(5):
        d1 = (pd.Timestamp("2026-11-23") + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
        d2 = (pd.Timestamp("2026-11-30") + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
        for r in ROOMS:
            for p in PER:
                a, b = B1[(d1, r, p)], B2[(d2, r, p)]
                if a == b:
                    same += 1
                else:
                    diff += 1
                    (only1 if a else only2).append(f"{d2[5:]} {r} {p}")
    L.append(f"  same {same}, different {diff}")
    L.append(f"  booked only in week 1 ({len(only1)}): " + ", ".join(only1))
    L.append(f"  booked only in week 2 ({len(only2)}): " + ", ".join(only2))
    txt = "\n".join(L) + "\n"
    open(os.path.join(HERE, "t52_schedule_w2_numbers.txt"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
