"""
Shared pieces for the three-week analyses (11/21-12/11): t54-t59, t62, t63. RSSI sheet only.
(The two-week version is two_weeks.py; its outputs are kept in old_versions/two_weeks_analysis/.)

data()        36-s RSSI of the three weeks end to end (each step 36 s, checked), 50,400 samples
judgement()   windows of 17 samples moved by 1, stamped at the first sample, at least 5 valid, SD in dB floored at 0.3;
              links usable per week by the t23 rule inside that week; T per link = 99th percentile of the SDs of the
              windows lying wholly inside 9:00-18:40 of the SIX weekend days (11/21, 11/22, 11/28, 11/29, 12/05, 12/06);
              a weekend day is judged with T made from the other five; none <= T < unsure <= 1.1 T < reaction.
              Cached in _cache_three_weeks_judge.npz.
schedule()    the three weeks of the reservation screens (t45, t52, t61), with a class flag (use == 授業)
rooms_over()  for each of the 13 rooms, the links whose ellipse (t30) covers a cell of it (t46)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlfeat                          # noqa: E402
mlfeat.ALIGN = "start"
from two_weeks import hm, Notes, booked, rooms_over, pair_key, PERIODS, L, WIN, ROOMS13   # noqa: E402,F401

JUDGE_CACHE = os.path.join(HERE, "_cache_three_weeks_judge.npz")
W1 = ["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
W2 = ["2026-11-28", "2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
W3 = ["2026-12-05", "2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
WEEKS = {"w1": W1, "w2": W2, "w3": W3}
WEEK_JA = {"w1": "第 1 週", "w2": "第 2 週", "w3": "第 3 週"}
SCHED = {"w1": "t45_room_schedule.csv", "w2": "t52_room_schedule_w2.csv", "w3": "t61_room_schedule_w3.csv"}
DAYS = W1 + W2 + W3
WEEKEND = W1[:2] + W2[:2] + W3[:2]
CLASS_DAYS = W1[2:] + W2[2:] + W3[2:]
QUIET_DAYS = ["2026-11-22", "2026-12-06"]      # Sundays with no booking at all in the 13 rooms
DOW = {d: ["土", "日", "月", "火", "水", "木", "金"][i % 7] for i, d in enumerate(DAYS)}
Q, MARGIN, FLOOR_DB, MIN_VALID = 99, 1.1, 0.3, 5


def label_day(d):
    return f"{d[5:].replace('-', '/')}（{DOW[d]}）"


def week_of(d):
    return next(w for w, days in WEEKS.items() if d in days)


def data():
    """the three week caches end to end (not cached again: the joined table is large)"""
    import common
    from t51_week2_overview import load_week2
    from t60_week3_overview import load_week3
    t1, X1 = common.load_rssi()
    t2, X2 = load_week2()
    t3, X3 = load_week3()
    ts = [pd.Series(pd.to_datetime(t).values) for t in (t1, t2, t3)]
    cols = sorted(set(X1.columns) | set(X2.columns) | set(X3.columns), key=lambda s: tuple(map(int, s.split("-"))))
    X = pd.concat([x.reindex(columns=cols) for x in (X1, X2, X3)], ignore_index=True)
    t = pd.DatetimeIndex(pd.concat(ts, ignore_index=True))
    assert len(t) == 50400 and (np.diff(t.values).astype("timedelta64[s]").astype(int) == 36).all()
    return t, X


def judge(t, X):
    import t34_judge_db as J4
    import t53_two_weeks_rooms as T53
    d = np.asarray(t.strftime("%Y-%m-%d"))
    sec = np.asarray(t.hour * 3600 + t.minute * 60 + t.second, dtype=np.int32)
    S = mlfeat.roll(X, L, MIN_VALID).std().clip(lower=FLOOR_DB)
    use = {w: set(T53.usable(S, d, t.hour, days)) for w, days in WEEKS.items()}
    links = [c for c in X.columns if any(c in u for u in use.values())]
    V = S[links].values
    lo, hi = mlfeat.covered(sec, L)
    ref = {day: (d == day) & (lo >= hm("09:00")) & (hi < hm("18:40")) for day in WEEKEND}
    p = lambda m: np.nanpercentile(V[m], Q, axis=0)
    T = p(np.any([ref[k] for k in WEEKEND], axis=0))
    lab = J4.label(V, T[None, :])
    for day in WEEKEND:
        Tu = p(np.any([ref[k] for k in WEEKEND if k != day], axis=0))
        m = d == day
        lab[m] = J4.label(V[m], Tu[None, :])
    lab[~np.isfinite(V)] = -1
    J = dict(d=np.asarray(d, dtype="U10"), sec=sec, links=np.asarray(links, dtype="U8"), lab=lab, v=V.astype(np.float32),
             T=T.astype(np.float32), **{f"use_{w}": np.isin(links, sorted(u)) for w, u in use.items()})
    J["P_day"] = np.vstack([p(ref[k]) for k in WEEKEND]).astype(np.float32)   # 99th percentile of each weekend day alone
    return J


def judgement(refresh=False):
    if os.path.exists(JUDGE_CACHE) and not refresh:
        z = np.load(JUDGE_CACHE, allow_pickle=False)
        J = {k: z[k] for k in z.files}
    else:
        t, X = data()
        J = judge(t, X)
        np.savez_compressed(JUDGE_CACHE, **J)
    J["d"] = J["d"].astype(str)
    J["links"] = J["links"].astype(str)
    J["all"] = J["use_w1"] & J["use_w2"] & J["use_w3"]
    return J


def schedule():
    S = pd.concat([pd.read_csv(os.path.join(HERE, n), dtype=str) for n in SCHED.values()], ignore_index=True)
    S["a"], S["b"] = S.start.map(hm), S.end.map(hm)
    S["cls"] = S.use == "授業"
    return S
