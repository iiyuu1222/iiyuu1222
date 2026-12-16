"""
t60: first look at the third week, 2026-12-05 (Sat) .. 12-11 (Fri), RSSI sheet only (as in all analyses).

Same checks as t51 for week 2: rows and time steps (and the step from the end of week 2), directed links in the sheet and
their reception, links that appear or disappear against week 2, links whose reception changed by more than 20 points,
and each node as receiver and sender over the three weeks.

Input : data/2026-12-05_to_2026-12-11_36s_5sheets.xlsx (sheet RSSI), cached in _cache_rssi_w3.pkl;
        weeks 1 and 2 through common.load_rssi and t51_week2_overview.load_week2
Output: t60_week3_numbers.txt
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import load_rssi                      # noqa: E402
from t51_week2_overview import load_week2, key, NODES   # noqa: E402

W3 = os.path.join(HERE, "data", "2026-12-05_to_2026-12-11_36s_5sheets.xlsx")
CACHE3 = os.path.join(HERE, "_cache_rssi_w3.pkl")
OUT = os.path.join(HERE, "t60_week3_numbers.txt")
LINES = []


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def load_week3():
    """RSSI sheet of the third week: (time Series, DataFrame of the directed links)."""
    if os.path.exists(CACHE3):
        r = pd.read_pickle(CACHE3)
    else:
        r = pd.read_excel(W3, sheet_name="RSSI")
        r.to_pickle(CACHE3)
    assert len(r) == 16800 and pd.to_datetime(r["Label"]).diff().dt.total_seconds().iloc[1:].eq(36).all()
    return pd.to_datetime(r["Label"]).rename("time"), r.drop(columns="Label")


def describe(name, t, X):
    av = X.notna().mean()
    note(f"[{name}] rows {len(X)}, {t.iloc[0]} -> {t.iloc[-1]}, every step 36 s; directed links in the sheet {X.shape[1]} of 306; "
         f"reception >= 99 % {int((av >= 0.99).sum())}, >= 90 % {int((av >= 0.9).sum())}, >= 50 % {int((av >= 0.5).sum())}, "
         f"< 10 % {int((av < 0.1).sum())}, < 1 % {int((av < 0.01).sum())}; empty rows {int(X.isna().all(axis=1).sum())}")
    per = X.notna().groupby(t.dt.strftime("%m/%d %a").values).mean().mean(axis=1)
    note(f"[{name}] mean reception per day: " + ", ".join(f"{k} {100 * v:.2f} %" for k, v in per.items()))
    return av


def main():
    t1, X1 = load_rssi()
    t2, X2 = load_week2()
    t3, X3 = load_week3()
    t1 = pd.to_datetime(t1)
    note(f"[join] step from the end of week 2 ({t2.iloc[-1]}) to the start of week 3 ({t3.iloc[0]}): "
         f"{(t3.iloc[0] - t2.iloc[-1]).total_seconds():.0f} s")
    av1 = describe("week 1", t1, X1)
    av2 = describe("week 2", t2, X2)
    av3 = describe("week 3", t3, X3)
    l2, l3 = set(X2.columns), set(X3.columns)
    note(f"[links] only in week 3, not in week 2 ({len(l3 - l2)}): " + ", ".join(f"{l} {100 * av3[l]:.2f} %" for l in sorted(l3 - l2, key=key)))
    note(f"[links] in week 2, not in week 3 ({len(l2 - l3)}): " + ", ".join(f"{l} {100 * av2[l]:.2f} %" for l in sorted(l2 - l3, key=key)))
    both = sorted(l2 & l3, key=key)
    d = av3[both] - av2[both]
    note(f"[links] in weeks 2 and 3 {len(both)}: reception change median {100 * d.median():+.2f} points; down > 20 points "
         f"{int((d < -0.2).sum())}, up > 20 points {int((d > 0.2).sum())}")
    note("[links] down most: " + ", ".join(f"{l} {100 * av2[l]:.2f}->{100 * av3[l]:.2f} %" for l in d.sort_values().index[:10]))
    note("[links] up most: " + ", ".join(f"{l} {100 * av2[l]:.2f}->{100 * av3[l]:.2f} %" for l in d.sort_values().index[::-1][:10]))
    all3 = sorted(set(X1.columns) & l2 & l3, key=key)
    A = pd.DataFrame({"w1": av1[all3], "w2": av2[all3], "w3": av3[all3]})
    stable = ((A >= 0.9).all(axis=1)).sum()
    note(f"[links] in all three weeks {len(all3)}; reception >= 90 % in every week {stable}")
    note("[nodes] node: as receiver, links in the sheet (of them >= 50 %) week 1 / week 2 / week 3; as sender, the same")
    for n in NODES:
        c = lambda X, av, i: (lambda ls: f"{len(ls)} ({int((av[ls] >= 0.5).sum())})")([l for l in X.columns if key(l)[i] == n])
        note(f"  {n:2d}: receiver {c(X1, av1, 1)} / {c(X2, av2, 1)} / {c(X3, av3, 1)}; "
             f"sender {c(X1, av1, 0)} / {c(X2, av2, 0)} / {c(X3, av3, 0)}")
    # links usable for the judgement (t23 rule inside the week, as t53)
    import mlfeat
    mlfeat.ALIGN = "start"
    import t53_two_weeks_rooms as T53
    import two_weeks as TW
    dd = np.asarray(t3.dt.strftime("%Y-%m-%d"))
    S3 = mlfeat.roll(X3, 17, 5).std().clip(lower=0.3)
    u3 = set(T53.usable(S3, dd, t3.dt.hour.values, sorted(set(dd))))
    J = TW.judgement()
    u1, u2 = set(J["links"][J["use_w1"]]), set(J["links"][J["use_w2"]])
    note(f"[usable] links usable by the t23 rule: week 1 {len(u1)}, week 2 {len(u2)}, week 3 {len(u3)}; in all three weeks "
         f"{len(u1 & u2 & u3)}; usable in weeks 1 and 2 but not in week 3: {', '.join(sorted(u1 & u2 - u3, key=key))}; "
         f"usable only in week 3: {', '.join(sorted(u3 - u1 - u2, key=key))}")
    # days without any reception at a node (as receiver), a sign of a stopped node
    for name, t, X in (("week 3", t3, X3),):
        day = t.dt.strftime("%m/%d").values
        for n in NODES:
            rx = [l for l in X.columns if key(l)[1] == n]
            if not rx:
                continue
            g = X[rx].notna().any(axis=1).groupby(day).mean()
            low = g[g < 0.5]
            if len(low):
                note(f"[nodes] {name}: node {n} received anything in less than half of the samples on " +
                     ", ".join(f"{k} ({100 * v:.2f} %)" for k, v in low.items()))
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
