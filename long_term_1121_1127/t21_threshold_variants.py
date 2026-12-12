# -*- coding: utf-8 -*-
"""
Task 21b: the class threshold of t15 made from the 10 evening blocks in other ways (max, mean + 2 SD, 2nd highest, mean + 1 SD,
mean): period labels per room, how many of the 10 evening blocks themselves would be called class (or not none), and the
break-window check. RSSI sheet only. Output: logs/t21_threshold_variants.log (via run_all.sh)
"""
from t15_rooms import *
Y, d, m, ref = window_ratios("cover")
U, R = decompose(Y, 1.0)
P = period_means(U, d, m, CLASS_DAYS)
def lab(score, thr):
    return np.where(score <= thr, "none", np.where(score <= thr + MARGIN, "unsure", "class"))
for room, n in ROOMS.items():
    ev = ref_blocks(U, d, m, n, CLASS_DAYS, 19*60, 20*60+30)
    late = ref_blocks(U, d, m, n, CLASS_DAYS, 20*60+30, 22*60)        # later evening, not used for the threshold
    we = ref_blocks(U, d, m, n, WEEKEND, 9*60, 18*60+40)              # weekend daytime
    sc = P[P.room == room].score.values
    out = []
    for name, thr in [("max", ev.max()), ("mean", ev.mean()), ("mean+1SD", ev.mean()+ev.std(ddof=1)), ("mean+2SD", ev.mean()+2*ev.std(ddof=1)), ("2nd", np.sort(ev)[-2])]:
        L = lab(sc, thr)
        c = {k: int((L == k).sum()) for k in ("class", "unsure", "none")}
        fe = int((lab(ev, thr) == "class").sum()); fu = int((lab(ev, thr) != "none").sum())
        fl = (lab(late, thr) == "class").mean(); fw = (lab(we, thr) == "class").mean()
        print(f"{room} {name:9s} T={2**thr:.3f} 1.1T={2**(thr+MARGIN):.3f}  periods class/unsure/none {c['class']}/{c['unsure']}/{c['none']}"
              f" | evening blocks (10) called class {fe}, not-none {fu} | 20:30-22:00 blocks called class {fl:.0%} (n={len(late)}) | weekend-day blocks called class {fw:.0%}")
    print(room, "evening blocks x:", np.round(np.sort(2**ev), 3), "geo-mean", round(2**ev.mean(), 3), "SD(log2)", round(ev.std(ddof=1), 3))

from scipy.stats import mannwhitneyu
print("--- break check (windows not used for labels)")
for name in ("max", "mean"):
    Q = P.copy()
    for room, n in ROOMS.items():
        ev = ref_blocks(U, d, m, n, CLASS_DAYS, 19*60, 20*60+30)
        thr = ev.max() if name == "max" else ev.mean()
        s = Q.room == room
        Q.loc[s, "label"] = lab(Q.loc[s, "score"].values, thr)
    B = breaks_check(U, d, m, Q)
    for room in ROOMS:
        b = B[B.room == room]
        a1 = b[b.kind == "class ends or starts"].score; a0 = b[b.kind == "no class before or after"].score
        p = mannwhitneyu(a1, a0, alternative="greater").pvalue if len(a0) and len(a1) else float("nan")
        print(name, room, f"next to class: {2**a1.median():.2f} (n={len(a1)})  no class either side: {2**a0.median() if len(a0) else float('nan'):.2f} (n={len(a0)})  p={p:.4f}")
# 5451 periods that change
ev = ref_blocks(U, d, m, 16, CLASS_DAYS, 19*60, 20*60+30)
q = P[P.room == "5451"].copy(); q["max"] = lab(q.score.values, ev.max()); q["mean"] = lab(q.score.values, ev.mean()); q["x"] = 2**q.score
print(q[q["max"] != q["mean"]][["day", "period", "x", "max", "mean"]].to_string(index=False))
