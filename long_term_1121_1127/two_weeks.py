"""
Shared pieces for the two-week analyses t54-t59 (11/21-12/04). RSSI sheet only.

data()        36-s RSSI of both weeks end to end (t53.load_two_weeks)
judgement()   t53 judgement: windows of 17 samples moved by 1, stamped at the first sample, SD in dB floored at 0.3,
              T per link from the daytime 9:00-18:40 of the four weekend days (a weekend day judged without itself);
              cached in _cache_two_weeks_judge.npz
schedule()    both weeks of the reservation screens (t45 + t52), with a class flag (use == 授業)
rooms_over()  for each of the 13 rooms, the links whose ellipse (t30) covers a cell of it (t46)
Periods and breaks are those of the timetable: 1限 9:00-10:40, 2限 10:50-12:30, 3限 13:20-15:00, 4限 15:10-16:50,
5限 17:00-18:40, 6限 18:50-20:30.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlfeat                          # noqa: E402
mlfeat.ALIGN = "start"

JUDGE_CACHE = os.path.join(HERE, "_cache_two_weeks_judge.npz")
W1 = ["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
W2 = ["2026-11-28", "2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
DAYS = W1 + W2
WEEKEND = W1[:2] + W2[:2]
CLASS_DAYS = W1[2:] + W2[2:]
DOW = {d: ["土", "日", "月", "火", "水", "木", "金"][i % 7] for i, d in enumerate(DAYS)}
PERIODS = {1: ("09:00", "10:40"), 2: ("10:50", "12:30"), 3: ("13:20", "15:00"), 4: ("15:10", "16:50"),
           5: ("17:00", "18:40"), 6: ("18:50", "20:30")}
L = 17
WIN = (L - 1) * 36          # a window stamped at s covers s .. s + 576 s
ROOMS13 = ["5241", "5242", "5251", "5261", "5262", "5271", "5274", "5341", "5342", "5351", "5374", "5441", "5451"]


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:5]) * 60


def label_day(d):
    return f"{d[5:].replace('-', '/')}（{DOW[d]}）"


class Notes:
    def __init__(self, path):
        self.path, self.lines = path, []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.lines.append(s)

    def save(self):
        open(self.path, "w", encoding="utf-8").write("\n".join(self.lines) + "\n")


def data():
    """the two week caches end to end (not cached again: the joined table is 60 MB)"""
    import t53_two_weeks_rooms as T53
    t, X = T53.load_two_weeks()
    assert len(t) == 33600 and (np.diff(t.values).astype("timedelta64[s]").astype(int) == 36).all()
    return t, X


def judgement(refresh=False):
    if os.path.exists(JUDGE_CACHE) and not refresh:
        z = np.load(JUDGE_CACHE, allow_pickle=False)
        J = {k: z[k] for k in z.files}
    else:
        import t53_two_weeks_rooms as T53
        t, X = data()
        J0 = T53.judge(t, X)
        J = dict(d=np.asarray(J0["d"], dtype="U10"), sec=J0["sec"], links=J0["links"].astype("U8"), lab=J0["lab"], v=J0["v"], T=J0["T"].astype(np.float32),
                 use_w1=np.isin(J0["links"], J0["use"]["w1"]), use_w2=np.isin(J0["links"], J0["use"]["w2"]))
        np.savez_compressed(JUDGE_CACHE, **J)
    J["d"] = J["d"].astype(str)
    J["links"] = J["links"].astype(str)
    J["both"] = J["use_w1"] & J["use_w2"]
    return J


def schedule():
    out = []
    for name in ("t45_room_schedule.csv", "t52_room_schedule_w2.csv"):
        S = pd.read_csv(os.path.join(HERE, name), dtype=str)
        out.append(S)
    S = pd.concat(out, ignore_index=True)
    S["a"], S["b"] = S.start.map(hm), S.end.map(hm)
    S["cls"] = S.use == "授業"
    return S


def booked(S, day, room, a, b):
    """share of [a, b) (seconds) covered by class bookings and by other bookings of the room on that day"""
    m = S[(S.date == day) & (S.room == room)]
    ov = lambda X: sum(max(0, min(b, r.b) - max(a, r.a)) for r in X.itertuples()) / (b - a)
    return ov(m[m.cls]), ov(m[~m.cls])


def rooms_over(links):
    """room -> indices of links (in the given list) that pass over it (ellipse of t30 covers a cell of the room)"""
    import t46_rooms_all as R46
    out = {}
    for f, rooms in R46.ROOMS.items():
        for room, sid in rooms:
            c, _ = R46.links_over(dict(links=np.asarray(links)), sid)
            out[room] = c
    return out


def pair_key(lk):
    a, b = map(int, str(lk).split("-"))
    return (min(a, b), max(a, b))
