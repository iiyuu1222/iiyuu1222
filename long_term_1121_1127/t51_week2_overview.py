"""
t51: first look at the second week, 2026-11-28 (Sat) .. 12-04 (Fri), RSSI sheet only (as in all analyses).

Compares with the first week (11/21-27): rows and time steps, directed links in the sheet and their reception, links
that appear or disappear, links whose reception changed by more than 20 points, and each node as receiver and sender.

Input : data/2026-11-28_to_2026-12-04_36s_5sheets.xlsx (sheet RSSI), cached in _cache_rssi_w2.pkl;
        the first week through common.load_rssi (_cache_rssi.pkl)
Output: t51_week2_numbers.txt
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import load_rssi   # noqa: E402

W2 = os.path.join(HERE, "data", "2026-11-28_to_2026-12-04_36s_5sheets.xlsx")
CACHE2 = os.path.join(HERE, "_cache_rssi_w2.pkl")
OUT = os.path.join(HERE, "t51_week2_numbers.txt")
NODES = [3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 23, 24]
LINES = []


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def load_week2():
    """RSSI sheet of the second week: (time Series, DataFrame of the directed links)."""
    if os.path.exists(CACHE2):
        r = pd.read_pickle(CACHE2)
    else:
        r = pd.read_excel(W2, sheet_name="RSSI")
        r.to_pickle(CACHE2)
    assert len(r) == 16800 and pd.to_datetime(r["Label"]).diff().dt.total_seconds().iloc[1:].eq(36).all()
    return pd.to_datetime(r["Label"]).rename("time"), r.drop(columns="Label")


def key(l):
    return tuple(map(int, l.split("-")))


def describe(name, t, X):
    av = X.notna().mean()
    note(f"[{name}] rows {len(X)}, {t.iloc[0]} -> {t.iloc[-1]}, every step 36 s; directed links in the sheet {X.shape[1]} of 306; "
         f"reception >= 90 % {int((av >= 0.9).sum())}, >= 50 % {int((av >= 0.5).sum())}, < 10 % {int((av < 0.1).sum())}, "
         f"< 1 % {int((av < 0.01).sum())}")
    per = X.notna().groupby(t.dt.strftime("%m/%d %a").values).mean().mean(axis=1)
    note(f"[{name}] mean reception per day: " + ", ".join(f"{k} {v:.1%}" for k, v in per.items()))
    return av


def main():
    t1, X1 = load_rssi()
    t2, X2 = load_week2()
    av1 = describe("week 1", pd.to_datetime(t1), X1)
    av2 = describe("week 2", t2, X2)
    l1, l2 = set(X1.columns), set(X2.columns)
    note(f"[links] only in week 2 ({len(l2 - l1)}): " + ", ".join(f"{l} {av2[l]:.1%}" for l in sorted(l2 - l1, key=key)))
    note(f"[links] only in week 1 ({len(l1 - l2)}): " + ", ".join(f"{l} {av1[l]:.1%}" for l in sorted(l1 - l2, key=key)))
    both = sorted(l1 & l2, key=key)
    d = av2[both] - av1[both]
    note(f"[links] in both weeks {len(both)}: reception change median {d.median():+.3f}; down > 20 points {int((d < -0.2).sum())}, "
         f"up > 20 points {int((d > 0.2).sum())}")
    note("[links] down most: " + ", ".join(f"{l} {av1[l]:.0%}->{av2[l]:.0%}" for l in d.sort_values().index[:10]))
    note("[links] up most: " + ", ".join(f"{l} {av1[l]:.0%}->{av2[l]:.0%}" for l in d.sort_values().index[::-1][:10]))
    note("[nodes] node: as receiver, links in the sheet (of them >= 50 %) week 1 -> week 2; as sender, the same")
    for n in NODES:
        rx1 = [l for l in X1.columns if key(l)[1] == n]; rx2 = [l for l in X2.columns if key(l)[1] == n]
        tx1 = [l for l in X1.columns if key(l)[0] == n]; tx2 = [l for l in X2.columns if key(l)[0] == n]
        c = lambda av, ls: f"{len(ls)} ({int((av[ls] >= 0.5).sum())})"
        note(f"  {n:2d}: receiver {c(av1, rx1)} -> {c(av2, rx2)}; sender {c(av1, tx1)} -> {c(av2, tx2)}")
    rx8_1 = sorted([l for l in X1.columns if key(l)[1] == 8], key=key)
    rx8_2 = sorted([l for l in X2.columns if key(l)[1] == 8], key=key)
    new8 = [l for l in rx8_2 if l not in rx8_1]
    first = X2[new8].notna().any(axis=1)
    note(f"[node 8] links into 8: week 1 {rx8_1}; week 2 {rx8_2}; a new one is received from the first row "
         f"({t2[first].iloc[0]})")
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
