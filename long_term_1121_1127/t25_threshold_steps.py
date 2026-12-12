# -*- coding: utf-8 -*-
"""
Task 25: the threshold method step by step, for the threshold document (Claude Doc). RSSI sheet only.

Same method as t24_doc_figs.py (variant 3): windows of 17 samples moved by one sample, stamped at their FIRST sample
(mlfeat.ALIGN = "start"), >= 5 valid values, SD floored at 0.3 dB, divided by the link's weekend-daytime (9-18 h) median
SD; 80-min means (in log2); T = the highest of the 85 weekday-evening spans and the 1,668 weekend-daytime spans;
label: <= T none, <= 1.1 T unsure, above reaction.

Outputs:
  fig_doc_threshold_steps (pdf|png)  link 8->9 on Sat 11/21 and Tue 11/24: raw RSSI -> window SD -> ratio and 80-min values with T
  t25_threshold_numbers.txt          numbers of the worked example and of the sensitivity check (percentile T, margin)
Run: python t25_threshold_steps.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import t24_doc_figs as D                       # sets mlfeat.ALIGN = "start"
from common import load_rssi, category, save, HERE, INK, INK2, GRID, C1, C2
from mlfeat import TT_CORE, TT_PERIODS, roll

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
OUT = os.path.join(HERE, "t25_threshold_numbers.txt")
LINES = []
LINK = "8-9"
WE = ["2026-11-21", "2026-11-22"]
COLS = [("2026-11-21", "11/21（土）授業なし：T を決めた日"), ("2026-11-24", "11/24（火）授業あり")]
LABCOL = {"none": "#9e9e9e", "unsure": "#f4a582", "reaction": C2}
LABJA = {"none": "反応なし", "unsure": "判定できない", "reaction": "反応あり"}


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hms(s0):
    return f"{int(s0) // 3600}:{int(s0) % 3600 // 60:02d}:{int(s0) % 60:02d}"


def hm_round(s0):
    s0 = int(round(s0 / 60.0)) * 60
    return f"{s0 // 3600}:{s0 % 3600 // 60:02d}"


BOX = dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2)


def label(v, T, m=1.1):
    return "none" if v <= T else ("unsure" if v <= m * T else "reaction")


def worked_example(t, X):
    tt = pd.DatetimeIndex(t)
    S0 = roll(X[[LINK]], D.L, D.MINP).std()[LINK]
    S = S0.clip(lower=0.3)
    ref = category(tt) == "weekend_day"
    med = S[ref].median()
    Yv, d, sec = D.link_ratio(t, X, [LINK])
    ev, we = D.ref_spans(Yv, d, sec)
    ev, we = 2 ** ev[:, 0], 2 ** we[:, 0]
    n = len(we) // 2
    i, j = int(np.nanargmax(ev)), int(np.nanargmax(we))
    ev_max = (ev[i], D.CLASS_DAYS_[i // 17], 19 * 3600 + 36 * (i % 17))
    we_max = (we[j], WE[j // n], 9 * 3600 + 36 * (j % n))
    T = max(ev_max[0], we_max[0])
    note(f"[{LINK}] weekend-daytime median SD {med:.3f} dB (windows below 0.3 dB there: {(S0[ref] < 0.3).mean():.1%})")
    note(f"  evening spans {len(ev)}: {np.nanmin(ev):.3f}-{ev_max[0]:.3f}, max on {ev_max[1]} from {hms(ev_max[2])}")
    note(f"  weekend spans {len(we)}: max {we_max[0]:.3f} on {we_max[1]} from {hms(we_max[2])}; "
         f"11/21 max {np.nanmax(we[:n]):.3f}, 11/22 max {np.nanmax(we[n:]):.3f}")
    note(f"  T {T:.3f}, 1.1T {1.1 * T:.3f}")
    per = {}
    for day in D.CLASS_DAYS_ + WE:
        vals = []
        for (a, b) in TT_CORE:
            v, nw = D.spans(Yv, d, sec, day, D.hm(a) * 3600, D.hm(b) * 3600)
            vals.append((2 ** v[0], nw))
        per[day] = vals
        note(f"  {day}: " + ", ".join(f"{k + 1}限 {v:.2f} ({nw} windows)" for k, (v, nw) in enumerate(vals)))
    a, b = D.hm(TT_CORE[0][0]) * 3600, D.hm(TT_CORE[0][1]) * 3600
    m = (d == "2026-11-24") & (sec >= a) & (sec + 16 * 36 < b)
    note(f"  11/24 1限: {m.sum()} windows, first from {tt[m][0]:%H:%M:%S}, last from {tt[m][-1]:%H:%M:%S}; "
         f"SD median {S[m].median():.3f} dB, windows below 0.3 dB {(S0[m] < 0.3).sum()}, mean ratio (log2) {2 ** np.nanmean(np.log2(S[m] / med)):.3f}")
    # evening spans of 11/24 (for the figure)
    ev24 = ev[D.CLASS_DAYS_.index("2026-11-24") * 17:(D.CLASS_DAYS_.index("2026-11-24") + 1) * 17]
    k24 = int(np.nanargmax(ev24))
    return dict(S=S, med=med, Yv=Yv, d=d, sec=sec, tt=tt, T=T, we_max=we_max, ev_max=ev_max, per=per,
                ev24=(ev24[k24], 19 * 3600 + 36 * k24))


def sensitivity(t, X):
    Ssum = pd.read_csv(os.path.join(HERE, "t24_links_summary.csv"))
    links = list(Ssum.link[Ssum.usable])
    Yv, d, sec = D.link_ratio(t, X, links)
    ev, we = D.ref_spans(Yv, d, sec)
    n = we.shape[0] // 2
    we1, we2 = we[:n], we[n:]
    ok = np.isfinite(ev).sum(axis=0) >= 40
    per = {day: np.array([D.spans(Yv, d, sec, day, D.hm(a) * 3600, D.hm(b) * 3600)[0] for (a, b) in TT_CORE])
           for day in D.CLASS_DAYS_ + WE}

    def lab(v, T, m):
        out = np.where(v <= T, 0, np.where(v <= T + np.log2(m), 1, 2)).astype(float)
        out[~np.isfinite(v) | ~np.isfinite(T)] = np.nan
        return out

    L = len(links)
    note(f"[sensitivity] usable links {L}; weekend check leaves one weekend day out")
    for stat in ("max", 99, 95, 90):
        f = (lambda A: np.nanmax(A, axis=0)) if stat == "max" else (lambda A, q=stat: np.nanpercentile(A, q, axis=0))
        T = np.where(ok, f(np.vstack([ev, we1, we2])), np.nan)
        Tl = {WE[0]: np.where(ok, f(np.vstack([ev, we2])), np.nan), WE[1]: np.where(ok, f(np.vstack([ev, we1])), np.nan)}
        for m in (1.0, 1.1, 1.2):
            c = np.array([lab(per[day], T, m) for day in D.CLASS_DAYS_])
            w = np.array([lab(per[day], Tl[day], m) for day in WE])
            r, u, wr = np.nansum(c == 2), np.nansum(c == 1), np.nansum(w == 2)
            note(f"  T={stat!s:>4} margin {m}: class reaction {int(r)} ({r / L / 25:.1%}), unsure {int(u)}, "
                 f"weekend reaction {int(wr)} ({wr / L / 10:.1%}), median T {np.median(2 ** T[np.isfinite(T)]):.2f}")


def figure(t, X, E):
    S, med, Yv, d, sec, tt, T = E["S"], E["med"], E["Yv"], E["d"], E["sec"], E["tt"], E["T"]
    R = 2 ** Yv[:, 0]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.4), sharex="col", sharey="row")
    for c, (day, title) in enumerate(COLS):
        m = d == day
        x = tt[m]
        base = pd.Timestamp(day)
        at = lambda s: base + pd.Timedelta(seconds=float(s))
        for r in range(3):
            ax = axes[r, c]
            if day in WE:
                ax.axvspan(at(9 * 3600), at(18 * 3600 + 40 * 60), color="#e8f1fb", lw=0, zorder=0)
            else:
                for a, b in TT_PERIODS:
                    ax.axvspan(at(D.hm(a) * 3600), at(D.hm(b) * 3600), color="#fff1e3", lw=0, zorder=0)
                ax.axvspan(at(19 * 3600), at(20.5 * 3600), color="#ececec", lw=0, zorder=0)
            ax.yaxis.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        # (1) raw RSSI
        ax = axes[0, c]
        ax.plot(x, X.loc[m, LINK].values, color=C1, lw=0.6, marker=".", ms=1.6)
        ax.set_title(title, loc="left", fontsize=12)
        # (2) window SD
        ax = axes[1, c]
        ax.plot(x, S[m].values, color=INK, lw=0.7)
        ax.axhline(med, color=C1, lw=1.3, ls=(0, (5, 2)))
        if c == 0:
            ax.text(at(8.1 * 3600), 5.6, f"破線＝8→9 の土日の昼の中央値 {med:.2f} dB（③ ではこれが 1 倍）", ha="left", va="center",
                    fontsize=9, color=C1)
        # (3) ratio, 80-min values, T
        ax = axes[2, c]
        ax.plot(x, R[m], color="#b5b5b5", lw=0.6, zorder=2)
        ax.axhspan(T, 1.1 * T, color="#fde0cf", lw=0, zorder=1)
        ax.axhline(T, color=INK, lw=1.3, zorder=3)
        ax.axhline(1.1 * T, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=3)
        if c == 0:
            v, wday, s0 = E["we_max"]
            ax.plot([at(s0), at(s0 + 4800)], [v, v], color="#2b6cb0", lw=4, solid_capstyle="butt", zorder=4)
            ax.text(at(s0 + 2400), v * 1.18, f"T を決めた 80 分\n{hm_round(s0)}〜{hm_round(s0 + 4800)}：{v:.2f} 倍", ha="center",
                    va="bottom", fontsize=9, color="#2b6cb0", bbox=BOX, zorder=5)
            ax.text(at(8.1 * 3600), T * 0.9, f"T＝{T:.2f}", ha="left", va="top", fontsize=9.5, bbox=BOX, zorder=5)
            ax.text(at(8.1 * 3600), 1.1 * T * 1.04, f"1.1T＝{1.1 * T:.2f}", ha="left", va="bottom", fontsize=9, color=INK2,
                    bbox=BOX, zorder=5)
        else:
            for k, ((a, b), (v, _)) in enumerate(zip(TT_CORE, E["per"][day])):
                lb = label(v, T)
                ax.plot([at(D.hm(a) * 3600), at(D.hm(b) * 3600)], [v, v], color=LABCOL[lb], lw=4, solid_capstyle="butt", zorder=4)
                ax.text(at((D.hm(a) + D.hm(b)) / 2 * 3600), v * 1.1, f"{k + 1}限 {v:.2f}\n{LABJA[lb]}", ha="center", va="bottom",
                        fontsize=8.6, color=INK if lb != "reaction" else C2, bbox=BOX, zorder=5)
            v, s0 = E["ev24"]
            ax.plot([at(s0), at(s0 + 4800)], [v, v], color="#6f6f6f", lw=4, solid_capstyle="butt", zorder=4)
            ax.text(at(s0 + 2400), v * 0.86, f"この夜の最大\n{v:.2f}", ha="center", va="top", fontsize=8.6, color="#6f6f6f",
                    bbox=BOX, zorder=5)
        ax.set_yscale("log")
        ax.set_ylim(0.6, 14)
        ax.set_yticks([0.7, 1, 1.5, 2, 3, 5, 10])
        ax.set_yticklabels(["0.7", "1", "1.5", "2", "3", "5", "10"])
        ax.minorticks_off()
        ax.set_xlim(at(8 * 3600), at(21 * 3600))
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(8, 22, 2)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0, 0].set_ylabel("① 生の RSSI（dBm）", fontsize=10)
    axes[1, 0].set_ylabel("② 窓の標準偏差（dB）", fontsize=10)
    axes[2, 0].set_ylabel("③ 土日の昼の何倍か", fontsize=10)
    axes[1, 0].set_ylim(0, None)
    fig.text(0.01, 0.995, f"リンク 8→9（2 階 中央の廊下 → 教室 5251）で閾値 T を当てはめる流れ", fontsize=14, va="top")
    fig.text(0.01, 0.962, "② は 17 個（約 10 分）の窓を 36 秒ずつずらした標準偏差（窓の最初の時刻に表示）。"
             "③ の灰色の線は ② ÷ 土日の昼の中央値、太い横線は 80 分の平均。\n"
             "背景：水色＝土日の昼 9:00〜18:40、薄いオレンジ＝授業の時間（1〜5 限）、灰色＝平日の夜 19:00〜20:30。"
             "③ の薄いオレンジの帯＝T〜1.1T（判定できない）。", fontsize=9, va="top", color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.885, bottom=0.05, hspace=0.16, wspace=0.05)
    save(fig, "fig_doc_threshold_steps")


def main():
    t, X = load_rssi()
    E = worked_example(t, X)
    figure(t, X, E)
    sensitivity(t, X)
    with open(OUT, "w") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
