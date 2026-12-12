# -*- coding: utf-8 -*-
"""
Task 28: one class day in time order, and the fluctuation itself over the day. RSSI sheet only.
Judgement and windows as in t26 (17 samples about 10 min, shift 36 s, stamped at the FIRST sample, SD indicator,
T = 99th percentile of the no-class windows, reaction above 1.1 T).

Figures
  fig_short_day_links3d : 11/24 in time order (before class, periods, breaks, lunch, after class, night): node pairs whose
                          share of reacting windows in that band is 10 % or more, links between floors included.
                          Long bands: windows lying wholly inside. Breaks: windows that start from 5 min before to 5 min
                          after the start of the break (they cover at least about 5 min of the break).
  fig_short_fluct       : the SD ratio itself (window SD / the link's weekend-daytime median SD) of every link over the day,
                          11/21 (Sat) and 11/24 (Tue), with the median and 90th percentile over links on top.
Numbers: t28_day_fluct_numbers.txt
Run: python t28_day_fluct.py
"""
import os
import numpy as np
import pandas as pd

import t26_short_windows as S
import t27_timeline_links as T27
from mlfeat import covered, TT_PERIODS
from common import HERE, category

OUT = os.path.join(HERE, "t28_day_fluct_numbers.txt")
LINES = []
L = 17
DAY = "2026-11-24"
CLASSROOM_NODES = {9, 13, 16}


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


sec_of = T27.sec_of


def day_bands():
    long_ = [("1限前", "08:00", "09:00"), ("1限", "09:00", "10:40"), ("2限", "10:50", "12:30"), ("昼休み", "12:30", "13:20"),
             ("3限", "13:20", "15:00"), ("4限", "15:10", "16:50"), ("5限", "17:00", "18:40"), ("5限後", "18:40", "19:00"),
             ("夜", "20:30", "23:59")]
    brk = [("休み", "10:40"), ("休み", "15:00"), ("休み", "16:50")]
    out = [("inside", n, a, b) for n, a, b in long_] + [("break", n, a, None) for n, a in brk]
    return sorted(out, key=lambda r: sec_of(r[2]))


def band_window_mask(kind, a, b, d, sec, lo, hi, day):
    if kind == "inside":
        return (d == day) & (lo >= sec_of(a)) & (hi < sec_of(b))
    s0 = sec_of(a)
    return (d == day) & (sec >= s0 - 300) & (sec <= s0 + 300)


def fig_day_links3d(lab, links, d, sec):
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines
    import t17_explain3d as E
    from common import save, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    lo, hi = covered(sec, L)
    bands = day_bands()
    fig = plt.figure(figsize=(19, 7.6))
    ncol = 6; W = 1 / ncol
    note(f"[{DAY} in time order] pairs with share >= 10 %: band, same floor, between floors, all-link share")
    for i, (kind, n, a, b) in enumerate(bands):
        r, c = divmod(i, ncol)
        m = band_window_mask(kind, a, b, d, sec, lo, hi, DAY)
        ax = fig.add_axes([c * W, 0.47 - r * 0.45, W, 0.40])
        E.building(ax, label_rooms=False, floor_labels="left" if c == 0 else None)
        sh = T27.pair_shares(lab, links, m)
        k = T27.draw_pairs(ax, E, sh, C2)
        for f in (2, 3, 4):
            E.draw_nodes(ax, f, s=50, fs=5.2)
        E.limits(ax, left=60 if c == 0 else 10, right=10)
        ax.set_anchor("N")
        tot = np.nanmean(lab[m] == 2) * 100
        when = f"{a}〜{b}" if kind == "inside" else f"{a} をまたぐ窓"
        if b == "23:59":
            when = f"{a}〜24:00"
        ax.set_title(f"{i + 1}. {n}（{when}）\n全体 {tot:.1f} %　10 % 以上 {k['same'] + k['between']} 組",
                     fontsize=9.5, loc="left")
        note(f"  {n} {when}: same {k['same']}, between {k['between']}, all-link share {tot:.1f} %")
    hs = [mlines.Line2D([], [], color=col or C2, lw=lw, label=lab_) for _, col, lw, lab_ in T27.LEVELS]
    fig.legend(handles=hs, loc="lower right", fontsize=9.5, frameon=False, ncol=3,
               title="その時間帯の窓のうち反応ありの割合（2 方向の平均）", title_fontsize=9.5, bbox_to_anchor=(0.99, 0.0))
    fig.text(0.01, 0.995, "11/24（火）を時間の順に：どのノードの間が反応したか（10 分の窓の揺れ、階をまたぐ線も）",
             fontsize=13.5, va="top")
    save(fig, "fig_short_day_links3d")


def fig_fluct(ratio, links, d, sec, T):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from common import save, INK, INK2, GRID, C1, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    fl = T27.floors(links); same = fl[:, 0] == fl[:, 1]
    nodes = [set(map(int, Lk.split("-"))) for Lk in links]
    room = np.array([bool(n & CLASSROOM_NODES) for n in nodes])
    cls_mask = np.isin(d, S.CLS) & np.any([(sec >= sec_of(a)) & (sec < sec_of(b)) for a, b in TT_PERIODS], axis=0)
    score = np.nanmean(ratio[cls_mask], axis=0)
    groups = [("教室の列（9・13・16）を含む", room), ("そのほか・同じ階", ~room & same), ("そのほか・階をまたぐ", ~room & ~same)]
    order, bounds = [], []
    for name, g in groups:
        idx = np.where(g)[0]
        idx = idx[np.argsort(-np.nan_to_num(score[idx], nan=-9))]
        bounds.append((name, len(order), len(order) + len(idx)))
        order += list(idx)
    pos = lambda v: (v + 1) / 4                       # log2 ratio -1..3 (0.5 to 8 times) -> 0..1
    cmap = LinearSegmentedColormap.from_list("f", [(0, "#dcdcdc"), (pos(0), "#ffffff"), (pos(1), "#fdd0a2"),
                                                   (pos(1.6), "#fd8d3c"), (pos(2.3), "#d94801"), (1, "#7f2704")])
    cmap.set_bad("#c9d6e6")
    days = [("2026-11-21", "11/21（土）"), (DAY, "11/24（火）")]
    fig = plt.figure(figsize=(15, 12.4))
    medT = 2 ** np.nanmedian(T)
    for k, (day, title) in enumerate(days):
        y0 = (0.51, 0.045)[k]
        dm = d == day
        hr = sec[dm] / 3600
        A = ratio[dm][:, order]
        # top strip: median and 90th percentile over links
        ax = fig.add_axes([0.13, y0 + 0.335, 0.80, 0.085])
        med = 2 ** np.nanmedian(A, axis=1); p90 = 2 ** np.nanpercentile(A, 90, axis=1)
        ax.plot(hr, p90, color=C2, lw=1.0, label="上位 10 % のリンク（90 パーセンタイル）")
        ax.plot(hr, med, color=INK, lw=1.0, label="真ん中のリンク（中央値）")
        ax.axhline(medT, color=INK2, ls="--", lw=0.8)
        ax.text(23.9, medT * 1.08, f"T の中央値 {medT:.2f} 倍", ha="right", va="bottom", fontsize=8, color=INK2)
        ax.set_yscale("log", base=2); ax.set_ylim(0.5, 8); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 2)); ax.tick_params(labelsize=8.5, labelbottom=False)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if day in S.CLS:
            for a, b in TT_PERIODS:
                ax.axvspan(S.D.hm(a), S.D.hm(b), color="#fff1e3", lw=0, zorder=0)
        ax.set_ylabel("揺れ（倍）", fontsize=9)
        ax.set_title(f"({'ab'[k]}) {title}　上：リンクを並べたときの揺れの中央値と上位 10 %、下：165 本それぞれの揺れ",
                     loc="left", fontsize=11)
        if k == 0:
            ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
        # heat map
        hx = fig.add_axes([0.13, y0, 0.80, 0.32])
        im = hx.imshow(A.T, aspect="auto", cmap=cmap, vmin=-1, vmax=3, interpolation="nearest",
                       extent=[hr[0], hr[-1] + 0.01, len(order), 0])
        for name, s0, s1 in bounds:
            hx.axhline(s1, color="white", lw=2.2)
            hx.text(-0.25, (s0 + s1) / 2, f"{name}\n{s1 - s0} 本", ha="right", va="center", fontsize=8.8, color=INK)
        if day in S.CLS:
            for a, b in TT_PERIODS:
                for x in (S.D.hm(a), S.D.hm(b)):
                    hx.axvline(x, color=INK2, lw=0.5, ls=":")
        hx.set_xlim(0, 24); hx.set_xticks(range(0, 25, 2)); hx.set_yticks([])
        hx.tick_params(labelsize=8.5)
        if k == 1:
            hx.set_xlabel("時刻（窓の最初の時刻）", fontsize=9.5)
        for s_ in ("top", "right", "left"):
            hx.spines[s_].set_visible(False)
    cx = fig.add_axes([0.945, 0.08, 0.012, 0.28])
    cb = fig.colorbar(im, cax=cx, ticks=[-1, 0, 1, 2, 3])
    cb.ax.set_yticklabels(["0.5 倍以下", "1 倍（ふだん）", "2 倍", "4 倍", "8 倍以上"], fontsize=8.5)
    cb.set_label("揺れ（そのリンクの土日の昼の中央値の何倍か）", fontsize=8.8)
    fig.text(0.01, 0.995, "時間ごとの揺れ（10 分の窓の標準偏差 ÷ そのリンクの土日の昼の中央値）", fontsize=14, va="top")
    fig.text(0.01, 0.972, "点線（下の図）・薄いオレンジ（上の図）＝ 1〜5 限。リンクは各グループの中で、授業中の揺れが大きい順に上から並べています。青灰色＝データなし。",
             fontsize=9.3, va="top", color=INK2)
    save(fig, "fig_short_fluct")


def fluct_numbers(ratio, d, sec):
    lo, hi = covered(sec, L)
    note("median SD ratio over links and windows (times), windows wholly inside the band | class days 11/23-27, weekend")
    for name, a, b in T27.EXTRA[:2] + T27.BANDS + T27.EXTRA[2:]:
        row = []
        for days in (S.CLS, S.WE):
            q = ratio[T27.band_mask(lo, hi, d, days, a, b)]
            row += [2 ** np.nanmedian(q), 2 ** np.nanpercentile(q, 90)]
        note(f"  {name} {a}-{b}: class days median {row[0]:.2f}, p90 {row[1]:.2f} | weekend median {row[2]:.2f}, p90 {row[3]:.2f}")
    w = np.zeros(len(d), bool); wk = np.zeros(len(d), bool)
    for a, b in T27.BREAKS:
        w |= T27.band_mask(lo, hi, d, S.CLS, a, b); wk |= T27.band_mask(lo, hi, d, S.WE, a, b)
    note(f"  breaks 15:00/16:50: class days median {2 ** np.nanmedian(ratio[w]):.2f}, p90 {2 ** np.nanpercentile(ratio[w], 90):.2f} | "
         f"weekend median {2 ** np.nanmedian(ratio[wk]):.2f}, p90 {2 ** np.nanpercentile(ratio[wk], 90):.2f}")


def main():
    t, X, links, d, sec, res = S.run()
    lab = res[(L, "sd", 99)]["lab"]; T = res[(L, "sd", 99)]["T"]
    tt = pd.DatetimeIndex(t)
    ratio = S.indicators(X, links, L, category(tt) == "weekend_day")["sd"]      # log2 of the SD ratio
    LINES.clear()
    fig_day_links3d(lab, links, d, sec)
    fluct_numbers(ratio, d, sec)
    fig_fluct(ratio, links, d, sec, T)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
