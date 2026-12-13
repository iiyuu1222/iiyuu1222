# -*- coding: utf-8 -*-
"""
Task 36: the numbers that the video page and the document quote about the videos, recomputed from the t37 four-step
judgement (T from weekend daytime) with the same frame rules as t32 (one frame every 2 windows, mean over +-2 windows; windows stamped at their
first sample). RSSI sheet only.

  - whole-building share curve on 11/21 (Sat) and 11/24 (Tue), 7:00-21:00, and its peak around each break
  - the places that top the "most reaction" list on 11/24 only for a moment, against their mean over 9:00-18:40
  - the time of the still frame (still_1124_1038.png)
Writes t36_video_numbers.txt.
Run: python t36_video_numbers.py
"""
import os
import numpy as np

import t29_map as M
import t30_heat as H
import t32_video as V

OUT = os.path.join(M.HERE, "t36_video_numbers.txt")
LINES = []


def note(s):
    print(s)
    LINES.append(s)


def hms(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main():
    J, G, W = H.setup()
    sec, d = J["sec"], J["d"]
    t0, t1 = V.hm("07:00"), V.hm("21:00")

    # whole-building share (the curve in the videos)
    for day in ("2026-11-21", "2026-11-24"):
        dm = d == day
        cs = V.curve(J, dm, 2)
        s = sec[dm]
        m = (s >= t0) & (s < t1)
        note(f"[curve] {day} 7:00-21:00 (mean of +-2 windows): min {np.nanmin(cs[m]) * 100:.1f} %, "
             f"max {np.nanmax(cs[m]) * 100:.1f} % at {hms(s[m][np.nanargmax(cs[m])])}")
        if day == "2026-11-24":
            for a, b, nm in (("10:30", "10:50", "10:40"), ("14:50", "15:10", "15:00"), ("16:40", "17:00", "16:50"),
                             ("12:20", "13:20", "昼休み")):
                mm = (s >= V.hm(a)) & (s < V.hm(b))
                k = np.nanargmax(cs[mm])
                note(f"[curve] 11/24 break {nm}: peak {cs[mm][k] * 100:.1f} % at window {hms(s[mm][k])} "
                     f"(windows starting {a}-{b})")
            mm = (s >= V.hm("09:00")) & (s < V.hm("16:50"))
            note(f"[curve] 11/24 9:00-16:50 median {np.nanmedian(cs[mm]) * 100:.1f} %")

    # frames of v1 and the places in the top-3 list
    day = "2026-11-24"
    sel = np.where((d == day) & (sec >= t0) & (sec < t1))[0]
    idx = sel[::2]
    heat, share = V.series(J, W, idx, 2)
    groups = V.place_groups(G)
    vals = {}
    for f, nm, m in groups:
        v = heat[m]
        ok = np.isfinite(v)
        if ok.sum(0).min() >= 8:
            vals[f"{f}F {nm}"] = np.nanmean(v, 0)
    tops = {}
    for k in range(len(idx)):
        for nm, val in V.top_places(G, heat[:, k]):
            tops.setdefault(nm, []).append(k)
    day_mask = (d == day) & (sec >= V.hm("09:00")) & (sec < V.hm("18:40"))
    r, ok = H.band_rates(J, day_mask)
    hd = H.heat(W, r, ok)
    for nm, ks in sorted(tops.items(), key=lambda kv: -len(kv[1])):
        f = int(nm[0])
        m = next(m for ff, n2, m in groups if f"{ff}F {n2}" == nm)
        dmean = float(np.nanmean(hd[m]))
        v = vals[nm]
        k = int(np.nanargmax(v))
        fm = (sec[idx] >= V.hm("09:00")) & (sec[idx] < V.hm("18:40"))
        note(f"[top3] {nm}: in the top-3 list in {len(ks)} of {len(idx)} frames; frame max {v[k] * 100:.1f} % at "
             f"{hms(sec[idx][k])}; mean of the day 9:00-18:40 {dmean * 100:.1f} % (mean of its frames there "
             f"{np.nanmean(v[fm]) * 100:.1f} %)")
    # a place that is high for a moment only: the largest ratio of frame max to the day mean, among top-3 entries
    best = []
    for nm in tops:
        m = next(m for ff, n2, m in groups if f"{ff}F {n2}" == nm)
        dmean = float(np.nanmean(hd[m]))
        v = vals[nm]
        best.append((np.nanmax(v) / max(dmean, 1e-6), nm))
    best.sort(reverse=True)
    note("[top3] largest frame max / day mean: " + ", ".join(f"{nm} {x:.0f}x" for x, nm in best[:4]))
    for nm in ("4F 院生室・5441",):
        if nm in vals:
            v = vals[nm]
            hi = np.where(v >= 0.5 * np.nanmax(v))[0]
            note(f"[top3] {nm}: frames at >= half its max: " + ", ".join(f"{hms(sec[idx][k])} {v[k] * 100:.0f}%" for k in hi))

    # the still frame
    k = int(np.argmin(np.abs(sec[idx] - V.hm("10:38"))))
    note(f"[still] frame window starts {hms(sec[idx][k])}; building share {share[k] * 100:.1f} %; top-3 "
         + ", ".join(f"{nm} {val * 100:.0f}%" for nm, val in V.top_places(G, heat[:, k])))
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
