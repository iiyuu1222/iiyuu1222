# -*- coding: utf-8 -*-
"""
Task 34: the per-link threshold judgement in FOUR steps, in dB (no division by "the usual fluctuation"). RSSI sheet only.

  (1) measure   RSSI of each directed link every 36 s (the RSSI sheet; environment sheets are not read).
  (2) window    17 consecutive samples (about 10 min), at least 5 of them valid, moved by ONE sample (36 s), stamped at its
                FIRST sample (mlfeat.ALIGN = "start"). Value = SD of the 17 RSSI values in dB (ddof 1), floored at 0.3 dB
                (RSSI comes in 1-dB steps, smaller differences mean nothing).
  (3) T         per link: the 99th percentile of the window SDs (dB) of the no-class windows = windows that lie completely
                inside class-day evenings 19:00-20:30 (11/23-27) or weekend daytime 9:00-18:40 (11/21, 11/22).
                A weekend day is judged with T made WITHOUT that day (evenings + the other weekend day).
  (4) compare   SD <= T: none (0);  T < SD <= 1.1 T: unsure (1);  SD > 1.1 T: reaction (2);  no data: -1.

The earlier version (t26) had one more step: dividing every SD by the link's weekend-daytime median SD. T was taken from
the divided values of the same link, so the window value and T were divided by the same number and the labels cannot
change. check() recomputes the old labels and counts the differences (only windows lying exactly on a line, by rounding).

Links: the 165 usable links of t24_links_summary.csv (data on at least 90 % of the samples).
Output: _cache_t34_judgement.npz (t, d, sec, links, lab, v = SD in dB, T, T_<weekend day>), t34_judge_numbers.txt
Run: python t34_judge_db.py
"""
import os
import numpy as np
import pandas as pd

import mlfeat
from common import load_rssi, HERE
from mlfeat import TT_PERIODS, roll, covered

mlfeat.ALIGN = "start"

CACHE = os.path.join(HERE, "_cache_t34_judgement.npz")
OUT = os.path.join(HERE, "t34_judge_numbers.txt")
WE = ["2026-11-21", "2026-11-22"]
CLS = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
L = 17
MIN_VALID = 5
FLOOR_DB = 0.3
Q = 99
MARGIN = 1.1
LINES = []


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:]) * 60


def usable_links():
    S = pd.read_csv(os.path.join(HERE, "t24_links_summary.csv"))
    return [str(x) for x in S.link[S.usable]]


def window_sd(X, links):
    """step 2: SD (dB) of each 17-sample window, stamped at its first sample"""
    return roll(X[links], L, MIN_VALID).std().clip(lower=FLOOR_DB).values


def ref_masks(d, sec):
    """windows lying completely inside the no-class times"""
    lo, hi = covered(sec, L)
    inside = lambda a, b: (lo >= a) & (hi < b)
    ev = np.isin(d, CLS) & inside(hm("19:00"), hm("20:30"))
    we = {day: (d == day) & inside(hm("09:00"), hm("18:40")) for day in WE}
    return ev, we


def thresholds(V, ev, we):
    """step 3: T per link (all no-class windows) and, for each weekend day, T without that day"""
    p = lambda A: np.nanpercentile(A, Q, axis=0)
    T = p(V[ev | we[WE[0]] | we[WE[1]]])
    Tw = {WE[0]: p(V[ev | we[WE[1]]]), WE[1]: p(V[ev | we[WE[0]]])}
    return T, Tw


def label(V, T):
    """step 4"""
    out = np.where(V <= T, 0, np.where(V <= MARGIN * T, 1, 2)).astype(np.int8)
    out[~np.isfinite(V)] = -1
    return out


def judge(V, d, T, Tw):
    lab = label(V, T[None, :])
    for day in WE:
        m = d == day
        lab[m] = label(V[m], Tw[day][None, :])
    return lab


def run():
    t, X = load_rssi()
    links = usable_links()
    tt = pd.DatetimeIndex(t)
    d = np.asarray(tt.strftime("%Y-%m-%d"))
    sec = np.asarray(tt.hour * 3600 + tt.minute * 60 + tt.second, dtype=np.int32)
    V = window_sd(X, links)
    ev, we = ref_masks(d, sec)
    T, Tw = thresholds(V, ev, we)
    lab = judge(V, d, T, Tw)
    out = dict(t=np.asarray(tt.values, "datetime64[s]"), d=np.asarray(d, dtype="U10"), sec=sec,
               links=np.asarray(links, dtype="U8"), lab=lab, v=V.astype(np.float32), T=T.astype(np.float32),
               **{"T_" + day: Tw[day].astype(np.float32) for day in WE})
    np.savez_compressed(CACHE, **out)
    return out, X, ev, we


def load(refresh=False):
    if os.path.exists(CACHE) and not refresh:
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    return run()[0]


def summary(J, ev, we):
    lab, d, sec = J["lab"], J["d"], J["sec"]
    T = J["T"].astype(float)
    n_ref = (ev | we[WE[0]] | we[WE[1]]).sum()
    note(f"[setup] {len(J['links'])} links, {len(d)} windows each (stamped every 36 s); no-class windows {n_ref} "
         f"(evenings {ev.sum()}, weekend {we[WE[0]].sum() + we[WE[1]].sum()})")
    note(f"[T] median {np.median(T):.3f} dB, quartiles {np.percentile(T, 25):.3f}-{np.percentile(T, 75):.3f} dB, "
         f"min {T.min():.3f}, max {T.max():.3f}")
    lo, hi = covered(sec, L)
    inside = lambda a, b: (lo >= a) & (hi < b)
    cls = np.isin(d, CLS)
    cats = {"no-class windows (in T)": ev | we[WE[0]] | we[WE[1]],
            "weekend daytime (that day left out)": we[WE[0]] | we[WE[1]],
            "class-day evenings 19:00-20:30 (in T)": ev,
            "night 0-6 h (never in T)": inside(0, 6 * 3600),
            "class periods 1-4": cls & np.any([inside(hm(a), hm(b)) for a, b in TT_PERIODS[:4]], axis=0)}
    for name, m in cats.items():
        q = lab[m]
        q = q[q >= 0]
        note(f"[share] {name}: reaction {np.mean(q == 2):.2%}, unsure {np.mean(q == 1):.2%}, none {np.mean(q == 0):.2%}")


def check(J, X):
    """the old 5-step labels (divide by the weekend-daytime median SD first) against the new ones"""
    from common import category
    tt = pd.DatetimeIndex(J["t"])
    links = [str(x) for x in J["links"]]
    S = roll(X[links], L, MIN_VALID).std().clip(lower=FLOOR_DB)
    ref = category(tt) == "weekend_day"
    R = np.log2(S / S[ref].median()).values
    ev, we = ref_masks(J["d"], J["sec"])
    T, Tw = thresholds(R, ev, we)
    # as in t26: on the log2 scale, 1.1 T is T + log2(1.1)
    old = np.where(R <= T, 0, np.where(R <= T + np.log2(MARGIN), 1, 2)).astype(np.int8)
    for day in WE:
        m = J["d"] == day
        old[m] = np.where(R[m] <= Tw[day], 0, np.where(R[m] <= Tw[day] + np.log2(MARGIN), 1, 2))
    old[~np.isfinite(R)] = -1
    new = J["lab"]
    ok = (old >= 0) & (new >= 0)
    diff = ok & (old != new)
    V = J["v"].astype(float)
    Tfull = np.tile(J["T"].astype(float), (len(V), 1))
    for day in WE:
        Tfull[J["d"] == day] = J["T_" + day]
    r = V[diff] / Tfull[diff]
    dev = np.min(np.abs(np.stack([r - 1, r - MARGIN])), axis=0) if diff.any() else np.array([0.0])
    note(f"[check] old 5-step labels vs new 4-step labels: {ok.sum()} windows with data, same {(~diff & ok).sum()}, "
         f"different {diff.sum()} ({diff.sum() / ok.sum():.4%}); at the different windows SD / T is within {dev.max():.5f} "
         f"of 1 or 1.1 (they lie on a line)")
    return diff.sum()


def main():
    J, X, ev, we = run()
    LINES.clear()
    summary(J, ev, we)
    check(J, X)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
