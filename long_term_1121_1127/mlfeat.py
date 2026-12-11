# -*- coding: utf-8 -*-
"""
Shared features for the machine-learning tasks t9-t12 (RSSI sheet only).

Per 36-s sample, over a centred window of L samples (L = 5: 3 min, L = 17: 10 min):
  sd    SD (n-1) of each of the 123 links used in t1-t8 (present in >= 90 % of the samples)
  mad   mean |x_t - x_t-1| of each of the 123 links (successive differences inside the window)
  level window mean of each of the 123 links minus the median of that link over the whole week
  recv  share of samples received in the window, for ALL 212 links (also the 89 weak links left out elsewhere)
A value needs >= 60 % of the window present (sd, mad, level); otherwise NaN. Missing values stay NaN.

Day / time labels (proxy, for interpretation only; there is no ground truth of occupancy):
  category()  of common.py; phase() below uses the class timetable of t8.
"""
from common import *

TT_PERIODS = [("09:00", "10:40"), ("10:50", "12:30"), ("13:20", "15:00"), ("15:10", "16:50"), ("17:00", "18:40")]
TT_CORE = [("09:10", "10:30"), ("11:00", "12:20"), ("13:30", "14:50"), ("15:20", "16:40"), ("17:10", "18:30")]
TT_BREAKS = [("10:40", "10:50"), ("12:30", "12:40"), ("13:10", "13:20"), ("15:00", "15:10"), ("16:50", "17:00")]
DAYS = WEEKEND + HOLIDAY + WEEKDAY


def hm(s):
    return int(s[:2]) * 60 + int(s[3:])


def in_spans(minute, spans):
    m = np.zeros(len(minute), bool)
    for a, b in spans:
        m |= (minute >= hm(a)) & (minute < hm(b))
    return m


def base():
    t, Xall = load_rssi()
    X, av = select_links(Xall)
    tt = pd.DatetimeIndex(t)
    day = np.asarray(tt.strftime("%Y-%m-%d"))
    minute = np.asarray(tt.hour * 60 + tt.minute) + np.asarray(tt.second) / 60.0
    return tt, day, minute, X, Xall


def rolling_features(X, Xall, L):
    mp = int(np.ceil(0.6 * L))
    r = X.rolling(L, center=True, min_periods=mp)
    sd = r.std()
    mad = X.diff().abs().rolling(L, center=True, min_periods=max(mp - 1, 1)).mean()
    level = r.mean() - X.median()
    recv = Xall.notna().astype(float).rolling(L, center=True, min_periods=1).mean()
    return {"sd": sd.add_prefix("sd_"), "mad": mad.add_prefix("mad_"), "level": level.add_prefix("lvl_"), "recv": recv.add_prefix("rcv_")}


def stack(F, names):
    return pd.concat([F[n] for n in names], axis=1)


def phase(day, minute):
    """Timetable phase of every sample: night, weekend_day, weekday_class, weekday_break, weekday_lunch, holiday_* , other."""
    p = np.full(len(day), "other", dtype=object)
    h = minute / 60
    p[(h >= 0) & (h < 6)] = "night"
    we = np.isin(day, WEEKEND); wk = np.isin(day, WEEKDAY); ho = np.isin(day, HOLIDAY)
    dayh = (h >= 9) & (h < 18)
    p[we & dayh] = "weekend_day"
    core = in_spans(minute, TT_CORE); brk = in_spans(minute, TT_BREAKS); lunch = in_spans(minute, [("12:40", "13:10")])
    for mask, pre in ((wk, "weekday"), (ho, "holiday")):
        p[mask & core] = f"{pre}_class"
        p[mask & brk] = f"{pre}_break"
        p[mask & lunch] = f"{pre}_lunch"
    return p
