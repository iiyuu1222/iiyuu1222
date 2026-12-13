# -*- coding: utf-8 -*-
"""
Task 37: the four-step judgement with T made from WEEKEND times only. RSSI sheet only.

Why: t34 made T from weekend daytime AND class-day evenings 19:00-20:30. On class days people are still in the
laboratories and on the corridors in the evening, so those windows move more than the weekend daytime and pushed T up
(evening_check() below gives the numbers). Here the evenings are dropped.

Steps (as in t34, only the reference changes):
  (1) RSSI of each directed link every 36 s.
  (2) window: 17 consecutive samples (about 10 min), at least 5 valid, moved by ONE sample (36 s), stamped at its FIRST
      sample; value = SD in dB (ddof 1), floored at 0.3 dB.
  (3) T per link = 99th percentile of the SDs of the reference windows (windows lying wholly inside the reference times).
  (4) SD <= T: none (0);  T < SD <= 1.1 T: unsure (1);  SD > 1.1 T: reaction (2);  no data: -1.

Two reference times:
  "day"   (MAIN)     weekend daytime 9:00-18:40 of 11/21 (Sat) and 11/22 (Sun).
                     A weekend day (all its windows) is judged with T from the OTHER weekend day only.
  "night" (CONTROL)  weekend nights: Saturday night 11/21 19:00 -> 11/22 06:00 and Sunday night 11/22 19:00 -> 11/23 06:00.
                     Windows starting inside one of these nights are judged with T from the OTHER night only.
A window belongs to a reference time when its whole span (first to last sample) lies inside it.

Output: _cache_t37_day.npz, _cache_t37_night.npz (keys as t34: t, d, sec, links, lab, v, T, T_<unit>), t37_judge_numbers.txt
Run: python t37_judge_weekend.py
"""
import os
import numpy as np
import pandas as pd

import mlfeat
import t34_judge_db as J4
from common import load_rssi, HERE
from mlfeat import TT_PERIODS, covered

mlfeat.ALIGN = "start"

OUT = os.path.join(HERE, "t37_judge_numbers.txt")
L, MIN_VALID, FLOOR_DB, Q, MARGIN = J4.L, J4.MIN_VALID, J4.FLOOR_DB, J4.Q, J4.MARGIN
WE, CLS = J4.WE, J4.CLS
hm = J4.hm
label = J4.label
NIGHTS = {"night1": ("2026-11-21 19:00", "2026-11-22 06:00"),     # Saturday night
          "night2": ("2026-11-22 19:00", "2026-11-23 06:00")}     # Sunday night
LAB_SIDE = {"NE", "E", "EV"}      # building_nodes.csv places on the east side, next to the laboratories
LINES = []


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def cache_path(ref):
    return os.path.join(HERE, f"_cache_t37_{ref}.npz")


def units(ref, t, d, sec):
    """reference windows of each unit, and the windows that are judged with T made without that unit"""
    lo, hi = covered(sec, L)
    if ref == "day":
        ref_m = {day: (d == day) & (lo >= hm("09:00")) & (hi < hm("18:40")) for day in WE}
        judged = {day: d == day for day in WE}
        return ref_m, judged
    t = np.asarray(t, "datetime64[s]")
    end = t + np.timedelta64((L - 1) * 36, "s")
    ref_m, judged = {}, {}
    for k, (a, b) in NIGHTS.items():
        a, b = np.datetime64(pd.Timestamp(a)), np.datetime64(pd.Timestamp(b))
        ref_m[k] = (t >= a) & (end < b)
        judged[k] = (t >= a) & (t < b)
    return ref_m, judged


def make(ref, t, d, sec, V):
    ref_m, judged = units(ref, t, d, sec)
    p = lambda m: np.nanpercentile(V[m], Q, axis=0)
    keys = list(ref_m)
    T = p(ref_m[keys[0]] | ref_m[keys[1]])
    Tu = {keys[0]: p(ref_m[keys[1]]), keys[1]: p(ref_m[keys[0]])}
    lab = label(V, T[None, :])
    for k in keys:
        m = judged[k]
        lab[m] = label(V[m], Tu[k][None, :])
    lab[~np.isfinite(V)] = -1
    return T, Tu, lab, ref_m


def run():
    t, X = load_rssi()
    links = J4.usable_links()
    tt = pd.DatetimeIndex(t)
    d = np.asarray(tt.strftime("%Y-%m-%d"))
    sec = np.asarray(tt.hour * 3600 + tt.minute * 60 + tt.second, dtype=np.int32)
    V = J4.window_sd(X, links)
    res = {}
    for ref in ("day", "night"):
        T, Tu, lab, ref_m = make(ref, tt.values, d, sec, V)
        out = dict(t=np.asarray(tt.values, "datetime64[s]"), d=np.asarray(d, dtype="U10"), sec=sec,
                   links=np.asarray(links, dtype="U8"), lab=lab, v=V.astype(np.float32), T=T.astype(np.float32),
                   **{"T_" + k: v.astype(np.float32) for k, v in Tu.items()},
                   **{"ref_" + k: m for k, m in ref_m.items()})
        np.savez_compressed(cache_path(ref), **out)
        res[ref] = out
    return res


def load(ref="day", refresh=False):
    if os.path.exists(cache_path(ref)) and not refresh:
        z = np.load(cache_path(ref), allow_pickle=False)
        return {k: z[k] for k in z.files}
    return run()[ref]


def link_groups(links):
    nodes = pd.read_csv(os.path.join(HERE, "building_nodes.csv")).set_index("node")
    g = []
    for lk in links:
        a, b = map(int, str(lk).split("-"))
        g.append(int(nodes.place[a] in LAB_SIDE) + int(nodes.place[b] in LAB_SIDE))
    return np.array(g)


GROUP_NAMES = {0: "neither end on the lab side", 1: "one end on the lab side", 2: "both ends on the lab side"}


def categories(J):
    d, sec = J["d"], J["sec"]
    lo, hi = covered(sec, L)
    inside = lambda a, b: (lo >= a) & (hi < b)
    cls = np.isin(d, CLS)
    t = np.asarray(J["t"], "datetime64[s]")
    end = t + np.timedelta64((L - 1) * 36, "s")
    wn = np.zeros(len(d), bool)
    for a, b in NIGHTS.values():
        wn |= (t >= np.datetime64(pd.Timestamp(a))) & (end < np.datetime64(pd.Timestamp(b)))
    return {"class periods 1-4": cls & np.any([inside(hm(a), hm(b)) for a, b in TT_PERIODS[:4]], axis=0),
            "breaks (start within 5 min of 10:40, 15:00, 16:50)": cls & np.any([np.abs(sec - hm(a)) <= 300 for a in ("10:40", "15:00", "16:50")], axis=0),
            "period 5 17:00-18:40": cls & inside(hm("17:00"), hm("18:40")),
            "class-day evenings 19:00-20:30": cls & inside(hm("19:00"), hm("20:30")),
            "class-day nights 20:30-24:00": cls & inside(hm("20:30"), 24 * 3600),
            "night 0-6 h (all 7 days)": inside(0, 6 * 3600),
            "weekend daytime 9:00-18:40": np.isin(d, WE) & inside(hm("09:00"), hm("18:40")),
            "weekend nights (Sat, Sun 19:00-06:00)": wn}


def share(lab, m, cols=None):
    q = lab[m] if cols is None else lab[m][:, cols]
    q = q[q >= 0]
    return np.mean(q == 2)


def evening_check(J34, Jd):
    """the evidence: class-day evening windows against the weekend-daytime T"""
    V = Jd["v"].astype(float)
    d, sec = Jd["d"], Jd["sec"]
    lo, hi = covered(sec, L)
    ev = np.isin(d, CLS) & (lo >= hm("19:00")) & (hi < hm("20:30"))
    weall = Jd["ref_" + WE[0]] | Jd["ref_" + WE[1]]
    grp = link_groups(Jd["links"])
    T = Jd["T"].astype(float)
    above = V[ev] > T[None, :]
    ok = np.isfinite(V[ev])
    note(f"[evening] class-day evening windows 19:00-20:30 ({ev.sum()} per link) above the weekend-daytime T: "
         f"{above[ok].mean():.2%} (about 1 % if the evenings were as quiet as the weekend daytime)")
    for g in (0, 1, 2):
        a, o = above[:, grp == g], ok[:, grp == g]
        note(f"[evening]   {GROUP_NAMES[g]} ({(grp == g).sum()} links): above T {a[o].mean():.2%}, "
             f"reaction (above 1.1 T) {share(Jd['lab'], ev, grp == g):.2%}")
    for day in CLS:
        m = (d == day) & (lo >= hm("19:00")) & (hi < hm("20:30"))
        note(f"[evening]   {day}: reaction {share(Jd['lab'], m):.2%} (" +
             ", ".join(f"{GROUP_NAMES[g].split(' on')[0]} {share(Jd['lab'], m, grp == g):.1%}" for g in (0, 1, 2)) + ")")
    p99 = lambda m: np.nanpercentile(V[m], 99, axis=0)
    r = p99(ev) / p99(weall)
    for g in (0, 1, 2):
        note(f"[evening]   p99 of the evening windows / p99 of the weekend daytime, {GROUP_NAMES[g]}: median {np.median(r[grp == g]):.3f}, "
             f"links above 1.2: {np.mean(r[grp == g] > 1.2):.0%}")
    rT = Jd["T"].astype(float) / J34["T"].astype(float)
    note(f"[evening] T(weekend daytime) / T(t34: weekend daytime + evenings): median {np.median(rT):.3f}; links lowered by more than "
         f"10 %: {np.mean(rT < 0.9):.0%}; unchanged: {np.mean(rT > 0.9995):.0%}")
    for g in (0, 1, 2):
        note(f"[evening]   {GROUP_NAMES[g]}: median {np.median(rT[grp == g]):.3f}, lowered by more than 10 %: {np.mean(rT[grp == g] < 0.9):.0%}")
    note("[evening] class days, reaction by the half hour the window starts in (T = weekend daytime):")
    for h2 in range(32, 48):
        m = np.isin(d, CLS) & (sec >= h2 * 1800) & (sec < h2 * 1800 + 1800)
        note(f"[evening]   {h2 // 2:02d}:{h2 % 2 * 30:02d}  all {share(Jd['lab'], m):5.1%}  " +
             "  ".join(f"{GROUP_NAMES[g].split(' on')[0]} {share(Jd['lab'], m, grp == g):5.1%}" for g in (0, 1, 2)))


def summary(name, J):
    T = J["T"].astype(float)
    refs = {k[4:]: J[k] for k in J if k.startswith("ref_")}
    if not refs:       # t34: class-day evenings and the two weekend days
        ev, we = J4.ref_masks(J["d"], J["sec"])
        refs = {"class-day evenings": ev, **we}
    note(f"[{name}] reference windows: " + ", ".join(f"{k} {m.sum()}" for k, m in refs.items()) +
         f"; T median {np.median(T):.3f} dB, quartiles {np.percentile(T, 25):.3f}-{np.percentile(T, 75):.3f}, "
         f"min {T.min():.3f}, max {T.max():.3f}")
    for c, m in categories(J).items():
        q = J["lab"][m]
        q = q[q >= 0]
        note(f"[{name}]   {c}: reaction {np.mean(q == 2):.2%}, unsure {np.mean(q == 1):.2%}, none {np.mean(q == 0):.2%}")


def main():
    res = run()
    J34 = J4.load()
    LINES.clear()
    note("== t34 (T from weekend daytime + class-day evenings 19:00-20:30), for comparison")
    summary("t34", J34)
    note("== MAIN: T from weekend daytime 9:00-18:40 only")
    summary("day", res["day"])
    note("== CONTROL: T from weekend nights 19:00-06:00 only")
    summary("night", res["night"])
    Td, Tn = res["day"]["T"].astype(float), res["night"]["T"].astype(float)
    r = Tn / Td
    note(f"[T] night / day per link: median {np.median(r):.3f}, quartiles {np.percentile(r, 25):.3f}-{np.percentile(r, 75):.3f}; "
         f"night T lower in {np.mean(r < 1):.0%} of the links, lower by more than 10 % in {np.mean(r < 0.9):.0%}")
    grp = link_groups(res["day"]["links"])
    for g in (0, 1, 2):
        note(f"[T]   {GROUP_NAMES[g]}: day median {np.median(Td[grp == g]):.3f} dB, night median {np.median(Tn[grp == g]):.3f} dB, "
             f"night/day median {np.median(r[grp == g]):.3f}")
    # the two weekend days and the two weekend nights against each other
    for name, J in (("day", res["day"]), ("night", res["night"])):
        ks = [k[2:] for k in J if k.startswith("T_")]
        for k in ks:
            other = [x for x in ks if x != k][0]
            m = J["ref_" + k]
            note(f"[{name}] reference windows of {k} judged with T of {other}: reaction {share(J['lab'], m):.2%} (" +
                 ", ".join(f"{GROUP_NAMES[g].split(' on')[0]} {share(J['lab'], m, grp == g):.1%}" for g in (0, 1, 2)) + ")")
    evening_check(J34, res["day"])
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
