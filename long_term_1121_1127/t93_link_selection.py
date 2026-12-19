"""
t93: how the 148 links were chosen, in percentages. For every column of the RSSI sheet (235 directed links) and every
week: the share (%) of the 10-min windows of the daytime (9-18 h) whose SD can be computed (>= 5 of 17 samples
received), on that week's weekend and on its weekdays (the t23 rule: both >= 50 % -> usable that week), and the share
of samples received. A link is used when it is usable in all three weeks.

Output t93_link_selection.csv (one row per link), t93_link_selection_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import mlfeat
import three_weeks as W

mlfeat.ALIGN = "start"
N = W.Notes(os.path.join(W.HERE, "t93_link_selection_numbers.txt"))


def pct(x):
    return f"{100 * x:.2f} %"


def main():
    t, X = W.data()
    X = X.astype(float)
    d = np.asarray(t.strftime("%Y-%m-%d"))
    hour = t.hour
    S = mlfeat.roll(X, W.L, W.MIN_VALID).std()
    day = (hour >= 9) & (hour < 18)
    rows = []
    for c in X.columns:
        r = {"リンク": c}
        ok_all = True
        for w, days in W.WEEKS.items():
            we = np.isin(d, days[:2]) & day
            wk = np.isin(d, days[2:]) & day
            a = 100 * S[c][we].notna().mean()
            b = 100 * S[c][wk].notna().mean()
            r[f"{w} 土日の昼 揺れが計算できた窓(%)"] = round(a, 2)
            r[f"{w} 平日の昼 揺れが計算できた窓(%)"] = round(b, 2)
            r[f"{w} 使える"] = bool(a >= 50 and b >= 50)
            ok_all &= r[f"{w} 使える"]
        r["受け取れたサンプル(%)"] = round(100 * X[c].notna().mean(), 2)
        r["使った（3週とも使える）"] = ok_all
        r["使えた週の数"] = sum(r[f"{w} 使える"] for w in W.WEEKS)
        rows.append(r)
    L = pd.DataFrame(rows)
    L.to_csv(os.path.join(W.HERE, "t93_link_selection.csv"), index=False, encoding="utf-8-sig")
    n = len(L)
    used = L[L["使った（3週とも使える）"]]
    N(f"links in the RSSI sheet: {n}")
    for k, lab in ((3, "usable in all three weeks (used)"), (2, "two weeks"), (1, "one week"), (0, "no week")):
        z = L[L["使えた週の数"] == k]
        N(f"  {lab}: {len(z)} ({pct(len(z) / n)})")
    for w in W.WEEKS:
        N(f"  {w}: usable {int(L[f'{w} 使える'].sum())} ({pct(L[f'{w} 使える'].mean())})")
    cols = [c for c in L.columns if "窓(%)" in c]
    mn = used[cols].min(axis=1)
    N(f"used 148: the lowest share of computable windows over the 6 conditions: median {mn.median():.2f} %, minimum {mn.min():.2f} %; "
      f"links whose lowest share is >= 90 %: {int((mn >= 90).sum())}, >= 99 %: {int((mn >= 99).sum())}")
    N(f"used 148: samples received median {used['受け取れたサンプル(%)'].median():.2f} %, minimum {used['受け取れたサンプル(%)'].min():.2f} %")
    other = L[~L["使った（3週とも使える）"]]
    mx = other[cols].min(axis=1)
    N(f"not used {len(other)}: the lowest share: median {mx.median():.2f} %; samples received median {other['受け取れたサンプル(%)'].median():.2f} %, "
      f"maximum {other['受け取れたサンプル(%)'].max():.2f} %")
    N.save()


if __name__ == "__main__":
    main()
