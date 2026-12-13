# -*- coding: utf-8 -*-
"""
Task 38: the threshold judgement in FOUR steps with T from WEEKEND DAYTIME only, explained on ONE link (13 -> 9: sent by
node 13 in 5351 on 3F, received by node 9 in 5251 on 2F, straight below). RSSI sheet only. The judgement is t37 "day":
  (1) measure RSSI every 36 s, (2) SD of each 10-min window (17 samples, moved by 36 s, stamped at its first sample,
  floored at 0.3 dB), (3) T per link = 99th percentile of the weekend-daytime windows (9:00-18:40 of 11/21 and 11/22),
  (4) compare with T and 1.1 T. A weekend day is judged with T from the other weekend day.
Same figures as t35 (which used t34: T also from the class-day evenings), redrawn with the new T.

Figures
  fig_w0_flow      the four steps in boxes
  fig_w1_what      what a threshold is (a thermometer, then our numbers in dB)
  fig_w2_window    steps 1-2: raw RSSI and the SD of one 10-min window (Sunday vs Tuesday, same clock time)
  fig_w3_make_T    step 3: which windows build T, and how T is read off (99th percentile) - plus 1.1 T
  fig_w4_compare   step 4: every window of 11/24 against T and 1.1 T; a zoom shows the windows moving by 36 s
  fig_w5_week      the same link over the whole week (weekend days with T from the other weekend day)
  fig_w6_T_all     each link has its own T: two links on 11/24, and T of all 165 links
Numbers: t38_threshold_numbers.txt
Run: python t38_threshold_weekend.py
"""
import os
import numpy as np
import pandas as pd

import mlfeat
import t29_map as M
import t34_judge_db as J4          # constants (L, MARGIN, FLOOR_DB, Q) and hm
import t37_judge_weekend as J7
from common import load_rssi, HERE
from mlfeat import covered

mlfeat.ALIGN = "start"

LINK = "13-9"
OTHER = "8-15"
L = J4.L
OUT = os.path.join(HERE, "t38_threshold_numbers.txt")
LINES = []
COL = {0: "#bdbdbd", 1: "#f6b98c", 2: "#c2410c"}
NAME = {0: "反応なし", 1: "どちらとも言えない", 2: "反応あり"}
BLUE = "#257de0"
GREEN = "#2f9e6e"
PERIODS = [("09:00", "10:40"), ("10:50", "12:30"), ("13:20", "15:00"), ("15:10", "16:50"), ("17:00", "18:40")]
DB_TICKS = [0.3, 0.5, 1, 2, 4, 8]


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


hm = J4.hm


def clock_s(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def arrow_name(lk):
    a, b = lk.split("-")
    return f"{a}→{b}"


def db_axis(ax, lo=0.25, hi=12, label="10 分の揺れ SD（dB）", which="y"):
    if which == "y":
        ax.set_yscale("log"); ax.set_ylim(lo, hi)
        ax.set_yticks(DB_TICKS); ax.set_yticklabels([f"{x:g}" for x in DB_TICKS])
        ax.minorticks_off()
        if label:
            ax.set_ylabel(label, fontsize=11)
    else:
        ax.set_xscale("log"); ax.set_xlim(lo, hi)


def data():
    t, X = load_rssi()
    J = J7.load("day")
    links = [str(x) for x in J["links"]]
    d, sec = J["d"], J["sec"]
    we = {day: J["ref_" + day] for day in J4.WE}
    V = J["v"].astype(float)
    Tday = np.tile(J["T"].astype(float), (len(d), 1))      # the T each window is judged with
    for day in J4.WE:
        Tday[d == day] = J["T_" + day]
    return dict(t=pd.DatetimeIndex(t), X=X, J=J, links=links, V=V, Tday=Tday, d=d, sec=sec,
                ref_win=we[J4.WE[0]] | we[J4.WE[1]], m_we=we[J4.WE[0]] | we[J4.WE[1]], we=we)


def setup_font():
    M._font()


def link_T(Dt, lk):
    j = Dt["links"].index(lk)
    return float(Dt["J"]["T"][j]), j


# ------------------------------------------------------------------ 0: the flow
def fig_flow():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from common import save
    setup_font()
    fig = plt.figure(figsize=(16, 3.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
    boxes = [("① 測る", "2 台のノードの間の\n電波の強さ（RSSI）を\n36 秒ごとに記録", "#eef4fb"),
             ("② 10 分の揺れを出す", "続けて並んだ 17 個の値の\nSD（標準偏差、dB）\n窓は 36 秒ずつずらす", "#eef4fb"),
             ("③ 閾値 T をつくる", "リンクごとに、人がいないはずの\n土日の昼（9:00〜18:40）の\n窓の SD の上から 1 % ＝ T", "#fdf0e6"),
             ("④ 比べて決める", "SD が T 以下 → 反応なし\nT〜1.1T → どちらとも\n1.1T より上 → 反応あり", "#fdf0e6")]
    w, gap = 22.0, 3.2
    for i, (head, body, fc) in enumerate(boxes):
        x = 1.5 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 3.5), w, 22.5, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#9aa7b5", lw=1.2))
        ax.text(x + w / 2, 21.3, head, ha="center", va="center", fontsize=15.5, color="#1c1c1c")
        ax.text(x + w / 2, 10.6, body, ha="center", va="center", fontsize=12, color="#333333", linespacing=1.6)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.2, 14.5), xytext=(x + w + 0.6, 14.5),
                        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.6, mutation_scale=18))
    ax.text(1.5, 28.4, "閾値による判定の流れ（リンク 1 本ずつ、10 分の窓 1 つずつ）。SD も T も dB のまま比べる", fontsize=15, va="center")
    ax.text(50, 1.0, "T はリンクごとに別々（そのリンクの揺れ方に合わせた線）。③ には土日の昼だけを使う（授業日の夜は研究室などに人がいるので使わない）。"
                     "判定（④）は時間割を見ずに、すべての窓で行う。", fontsize=10.5, color="#555555", ha="center")
    save(fig, "fig_w0_flow")


# ------------------------------------------------------------------ 1: what a threshold is
def groups_1124(Dt, j):
    V, d, sec = Dt["V"], Dt["d"], Dt["sec"]
    v = V[:, j]
    lo, hi = covered(sec, L)
    cls = np.zeros(len(d), bool)
    for a, b in PERIODS[:4]:
        cls |= (d == "2026-11-24") & (lo >= hm(a)) & (hi < hm(b))
    brk = np.zeros(len(d), bool)
    for a in ("10:40", "15:00", "16:50"):
        brk |= (d == "2026-11-24") & (np.abs(sec - hm(a)) <= 300)
    ref = v[Dt["ref_win"] & np.isfinite(v)]
    return ref, v[cls & np.isfinite(v)], v[brk & np.isfinite(v)]


def fig_what(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    T, j = link_T(Dt, LINK)
    up = J4.MARGIN * T
    ref, vc, vb = groups_1124(Dt, j)
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(16, 6.6))
    ax = fig.add_axes([0.04, 0.12, 0.26, 0.72])
    ax.set_xlim(0, 1); ax.set_ylim(35.5, 39.2)
    ax.axhspan(35.5, 37.5, color="#eef0f2"); ax.axhspan(37.5, 39.2, color="#fde3d3")
    ax.axhline(37.5, color="#c2410c", lw=2.5)
    ax.text(0.03, 37.56, "37.5 ℃ ＝ 閾値（境目の線）", fontsize=12.5, color="#c2410c", va="bottom")
    ax.text(0.5, 38.6, "熱がある\n（いつもと違う）", ha="center", va="center", fontsize=13)
    ax.text(0.5, 35.85, "平熱（いつも通り）", ha="center", va="center", fontsize=13, color="#444444")
    ax.scatter(rng.uniform(0.1, 0.9, 14), rng.normal(36.5, 0.25, 14), s=40, color="#888888", zorder=5)
    ax.scatter([0.3, 0.62], [38.1, 38.3], s=60, color="#c2410c", zorder=5)
    ax.set_xticks([]); ax.set_ylabel("体温（℃）", fontsize=11)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) 身近な例：体温計", fontsize=13, loc="left")
    bx = fig.add_axes([0.40, 0.12, 0.57, 0.72])
    groups = [("土日の昼\n（T をつくった窓）", ref, "#888888"), ("11/24 授業中\n（1〜4 限）", vc, BLUE),
              ("11/24 休み時間\n（またぐ窓）", vb, "#c2410c")]
    for k, (nm, vals, c) in enumerate(groups):
        x = k + rng.uniform(-0.28, 0.28, len(vals))
        bx.scatter(x, vals, s=6 if len(vals) > 500 else 14, color=c, alpha=0.45 if len(vals) > 500 else 0.75, lw=0)
        bx.text(k, 0.235, nm, ha="center", va="top", fontsize=11)
        bx.text(k + 0.33, np.nanmax(vals) if k else T * 1.6, f"1.1T より上\n{np.mean(vals > up):.1%}" if k == 0 else f"1.1T より上\n{np.mean(vals > up):.0%}", fontsize=10.5,
                va="center", color=c)
    db_axis(bx, 0.25, 12, "10 分の揺れ SD（dB）")
    bx.set_xlim(-0.6, 2.75); bx.set_xticks([])
    bx.axhline(T, color="#c2410c", lw=2.2)
    bx.axhline(up, color="#c2410c", lw=1.2, ls="--")
    bx.axhspan(T, up, color="#f6b98c", alpha=0.35, lw=0)
    bx.text(2.73, T * 0.97, f"T = {T:.2f} dB", ha="right", va="top", fontsize=12, color="#c2410c")
    bx.text(2.73, up * 1.03, f"1.1T = {up:.2f} dB", ha="right", va="bottom", fontsize=10.5, color="#c2410c")
    for sp in ("top", "right", "bottom"):
        bx.spines[sp].set_visible(False)
    bx.set_title(f"(b) この研究の場合：リンク {arrow_name(LINK)}（5351 の 13 → 真下の 5251 の 9）の 10 分の窓 1 つ 1 つ",
                 fontsize=13, loc="left")
    fig.text(0.04, 0.97, "そもそも閾値（しきいち）とは：「この線より上なら いつもと違う」と決めた境目の値", fontsize=16, va="top")
    fig.text(0.04, 0.915, "体温なら 37.5 ℃。この研究では「10 分間の電波の揺れ（SD、dB）」に線を引く。"
                          "線はリンクごとに、人がいないはずの土日の昼の揺れから決める（③）。", fontsize=11, va="top", color="#444444")
    save(fig, "fig_w1_what")
    note(f"[what] {LINK}: T {T:.3f} dB, 1.1T {up:.3f} dB; weekend-daytime windows {len(ref)}, above 1.1T {np.mean(ref > up):.2%}, "
         f"above T {np.mean(ref > T):.2%}; 11/24 class 1-4 above 1.1T {np.mean(vc > up):.1%} (n {len(vc)}); "
         f"breaks above 1.1T {np.mean(vb > up):.1%} (n {len(vb)})")


# ------------------------------------------------------------------ 2: one window
def fig_window(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    t, X = Dt["t"], Dt["X"]
    T, j = link_T(Dt, LINK)
    x = X[LINK].values
    S = Dt["V"][:, j]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.08, hspace=0.42)
    for ax, day, lab in zip(axes, ("2026-11-22", "2026-11-24"), ("11/22（日）授業なし", "11/24（火）授業あり")):
        m = (t >= pd.Timestamp(day + " 10:00")) & (t < pd.Timestamp(day + " 11:10"))
        hh = (t[m] - pd.Timestamp(day)).total_seconds() / 3600
        ax.plot(hh, x[m], color="#9aa7b5", lw=0.8, zorder=2)
        ax.scatter(hh, x[m], s=12, color="#555555", zorder=3)
        i0 = int(np.where(t >= pd.Timestamp(day + " 10:35"))[0][0])
        w = slice(i0, i0 + L)
        hw = (t[w] - pd.Timestamp(day)).total_seconds() / 3600
        vals = x[w]
        mu, sd = np.nanmean(vals), max(np.nanstd(vals, ddof=1), J4.FLOOR_DB)
        assert abs(sd - S[i0]) < 1e-4, (sd, S[i0])
        ax.axvspan(hw[0], hw[-1], color="#fde3d3", zorder=0)
        ax.scatter(hw, vals, s=30, color="#c2410c", zorder=4)
        ax.fill_between([hw[0], hw[-1]], mu - sd, mu + sd, color="#c2410c", alpha=0.15, zorder=1)
        ax.hlines(mu, hw[0], hw[-1], color="#c2410c", lw=1.2, zorder=3)
        ax.set_ylim(-88, -61)
        ax.annotate(f"この 10 分（17 個）の ばらつき\nSD ＝ {S[i0]:.2f} dB", xy=(hw[0], mu - sd),
                    xycoords="data", xytext=(0.2, 0.1), textcoords="axes fraction", fontsize=12.5, color="#c2410c",
                    va="bottom", bbox=dict(fc="white", ec="#c2410c", lw=0.8, boxstyle="round,pad=0.4"),
                    arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2))
        if day == "2026-11-24":
            for a, b, nm, c in (("10:00", "10:40", "1 限", "#9ab7da"), ("10:40", "10:50", "休み時間", "#1d4e89"),
                                ("10:50", "11:10", "2 限", "#9ab7da")):
                ax.hlines(-62.3, hm(a) / 3600, hm(b) / 3600, color=c, lw=7)
                ax.text((hm(a) + hm(b)) / 7200, -61.6, nm, ha="center", va="bottom", fontsize=10.5, color="#1d4e89")
        ax.set_title(f"{lab}　10:00〜11:10", fontsize=13, loc="left", pad=16)
        ax.set_xticks([10 + k / 6 for k in range(8)])
        ax.set_xticklabels([f"10:{k * 10:02d}" if k < 6 else f"11:{(k - 6) * 10:02d}" for k in range(8)], fontsize=10)
        ax.set_xlim(10, 11 + 12 / 60)
        ax.set_ylabel("RSSI（dBm）", fontsize=11)
        ax.grid(alpha=0.3)
        note(f"[window] {lab} 10:35 window of {LINK}: RSSI {np.nanmin(vals):.0f} to {np.nanmax(vals):.0f} dBm, "
             f"SD {S[i0]:.3f} dB, label {NAME[int(Dt['J']['lab'][i0, j])]}")
    fig.text(0.07, 0.975, f"① ② 生の電波の強さ（RSSI）と、10 分の窓のばらつき（リンク {arrow_name(LINK)}、同じ時刻の日曜と火曜）",
             fontsize=15, va="top")
    fig.text(0.07, 0.935, "黒い点＝36 秒ごとの RSSI。赤い帯＝10:35 から始まる 10 分の窓（17 個）。帯の中の薄い赤＝平均 ± SD。"
                          "人が通ると電波がさえぎられたり反射したりして、値が上下にばらつく。", fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_w2_window")


# ------------------------------------------------------------------ 3: making T
def fig_make_T(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    T, j = link_T(Dt, LINK)
    up = J4.MARGIN * T
    v = Dt["V"][:, j]
    refm = Dt["ref_win"] & np.isfinite(v)
    ref = np.sort(v[refm])[::-1]
    n = len(ref)
    above = int((ref > T).sum())
    fig = plt.figure(figsize=(16, 9.4))
    ax = fig.add_axes([0.06, 0.53, 0.42, 0.32])
    days = J4.WE + J4.CLS
    names = ["11/21（土）", "11/22（日）", "11/23（月・祝）", "11/24（火）", "11/25（水）", "11/26（木）", "11/27（金）"]
    for r, day in enumerate(days):
        y = 6 - r
        ax.add_patch(plt.Rectangle((0, y + 0.15), 24, 0.7, fc="#f4f4f4", ec="none"))
        if day in J4.WE:
            ax.add_patch(plt.Rectangle((9, y + 0.15), hm("18:40") / 3600 - 9, 0.7, fc=GREEN, ec="none"))
        else:
            for a, b in PERIODS:
                ax.add_patch(plt.Rectangle((hm(a) / 3600, y + 0.15), (hm(b) - hm(a)) / 3600, 0.7, fc="#cfdcec", ec="none"))
        ax.text(-0.4, y + 0.5, names[r], ha="right", va="center", fontsize=10.5)
    ax.set_xlim(0, 24); ax.set_ylim(0, 7.1)
    ax.set_xticks(range(0, 25, 3)); ax.set_xticklabels([f"{h}時" for h in range(0, 25, 3)], fontsize=9.5)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) T をつくる窓（緑）：土日の昼（人がほとんどいないはずの時間）", fontsize=12.5, loc="left")
    ax.text(0, -1.25, "緑＝土日の 9:00〜18:40（この中にすっぽり入る 10 分の窓だけ）。薄い青＝授業（1〜5 限、参考）。"
                      "\n授業日の夜は研究室などに人が残っているので使わない。夜中も使わない（確認用にとってある）。",
            fontsize=10, color="#444444", va="top", linespacing=1.5)
    bx = fig.add_axes([0.56, 0.53, 0.41, 0.32])
    bins = np.logspace(np.log2(0.25), np.log2(2.5), 50, base=2)
    bx.hist(ref, bins=bins, color=GREEN, alpha=0.85)
    bx.set_xscale("log", base=2)
    xt = [0.3, 0.4, 0.5, 0.7, 1, 1.5, 2]
    bx.set_xticks(xt); bx.set_xticklabels([f"{x:g}" for x in xt]); bx.minorticks_off()
    bx.axvline(T, color="#c2410c", lw=2.2); bx.axvline(up, color="#c2410c", lw=1.2, ls="--")
    yl = bx.get_ylim()[1]
    bx.text(T * 0.97, yl * 0.95, f"T = {T:.2f} dB\n（これより大きい窓は\n全体の 1 %）", ha="right", va="top", fontsize=11, color="#c2410c")
    bx.text(up * 1.03, yl * 0.6, f"1.1T = {up:.2f} dB", ha="left", fontsize=10.5, color="#c2410c")
    low = np.mean(ref <= 0.5)
    floor = np.mean(ref <= J4.FLOOR_DB + 1e-6)
    bx.text(up * 1.03, yl * 0.32, f"{low:.0%} の窓は 0.5 dB 以下。\n左端の山（{floor:.0%}）＝SD が 0.3 dB 未満で\n"
                                   "0.3 dB にそろえた窓。\nとびとびなのは RSSI が 1 dB 刻みのため。",
            fontsize=9.5, color="#555555", va="top")
    bx.set_xlabel("10 分の揺れ SD（dB）", fontsize=11); bx.set_ylabel("窓の数", fontsize=11)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title(f"(b) 緑の窓 {n:,} 個の SD の分布（リンク {arrow_name(LINK)}）", fontsize=12.5, loc="left")
    cx = fig.add_axes([0.06, 0.08, 0.91, 0.3])
    top = 60
    cols = ["#c2410c" if val > T else GREEN for val in ref[:top]]
    cx.bar(np.arange(1, top + 1), ref[:top], color=cols, width=0.8)
    cx.axhline(T, color="#c2410c", lw=1.8); cx.axhline(up, color="#c2410c", lw=1.0, ls="--")
    cx.annotate(f"{above} 番目と {above + 1} 番目の間 ＝ 上から 1 %（{n:,} 個 × 1 % ≒ {n / 100:.0f} 個）の位置 → T = {T:.2f} dB",
                xy=(above + 0.5, T), xytext=(above + 4, ref[0] * 0.8),
                fontsize=11.5, color="#c2410c", arrowprops=dict(arrowstyle="->", color="#c2410c"))
    cx.set_xlim(0.3, top + 0.7); cx.set_xlabel("大きい方からの順位", fontsize=11); cx.set_ylabel("SD（dB）", fontsize=11)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.set_title(f"(c) 緑の窓を大きい順に並べた（上位 {top} 個だけ表示）。赤い棒＝T より大きい窓（人がいない時間でもたまにある大きな揺れ）",
                 fontsize=12.5, loc="left")
    fig.text(0.06, 0.975, "③ 閾値 T のつくり方：人がいないはずの時間の揺れを集めて、「その中でも めったに出ない大きさ」に線を引く",
             fontsize=15, va="top")
    fig.text(0.06, 0.935, "99 パーセンタイル＝小さい順に並べて 99 % の位置の値（上から 1 %）。いちばん大きい値（最大値）にしないのは、"
                          "人がいない時間でも まれに大きく揺れること（偶然の雑音）があるから。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_w3_make_T")
    chk = float(np.percentile(ref, J4.Q))
    note(f"[make T] {LINK}: weekend-daytime windows with data {n} (11/21 {int((Dt['we'][J4.WE[0]] & np.isfinite(v)).sum())}, "
         f"11/22 {int((Dt['we'][J4.WE[1]] & np.isfinite(v)).sum())}); T {T:.3f} dB between ranks {above} and {above + 1} "
         f"({ref[above - 1]:.3f} and {ref[above]:.3f} dB); max {ref[0]:.3f} dB; windows above T {above}, above 1.1T {int((ref > up).sum())}; "
         f"<= 0.5 dB {low:.1%}, at the 0.3 dB floor {floor:.1%}; check 99th percentile recomputed {chk:.4f} dB")


# ------------------------------------------------------------------ 4: compare
def fig_compare(Dt):
    import matplotlib.pyplot as plt
    from common import save
    from matplotlib.colors import ListedColormap
    setup_font()
    T, j = link_T(Dt, LINK)
    up = J4.MARGIN * T
    v = Dt["V"][:, j]
    lab = Dt["J"]["lab"][:, j]
    d, sec, X = Dt["d"], Dt["sec"], Dt["X"]
    day = "2026-11-24"
    m = (d == day) & (sec >= 7 * 3600) & (sec < 21 * 3600)
    fig = plt.figure(figsize=(16, 10.6))
    ax = fig.add_axes([0.06, 0.6, 0.91, 0.28])
    for a, b in PERIODS:
        ax.axvspan(hm(a) / 3600, hm(b) / 3600, color="#e6eef8", lw=0, zorder=0)
        ax.text((hm(a) + hm(b)) / 7200, 9.5, f"{PERIODS.index((a, b)) + 1} 限", ha="center", fontsize=10, color="#1d4e89")
    hh = sec[m] / 3600
    for k in (0, 1, 2):
        mk = lab[m] == k
        ax.scatter(hh[mk], v[m][mk], s=9, color=COL[k], label=NAME[k], zorder=3)
    ax.axhline(T, color="#c2410c", lw=1.8); ax.axhline(up, color="#c2410c", lw=1.0, ls="--")
    ax.text(20.95, T * 0.93, f"T {T:.2f} dB", ha="right", va="top", fontsize=10.5, color="#c2410c")
    ax.text(20.95, up * 1.05, f"1.1T {up:.2f} dB", ha="right", va="bottom", fontsize=10, color="#c2410c")
    db_axis(ax, 0.25, 12, "SD（dB）")
    ax.set_xlim(7, 21)
    ax.set_xticks(range(7, 22)); ax.set_xticklabels([f"{h}:00" for h in range(7, 22)], fontsize=9.5)
    ax.legend(fontsize=10, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), markerscale=2.5, ncol=3)
    ax.set_title("(a) 11/24（火）7:00〜21:00 のすべての窓（点 1 つ＝10 分の窓 1 つ、窓の最初の時刻に置く）", fontsize=12.5, loc="left", pad=18)
    sx = fig.add_axes([0.06, 0.545, 0.91, 0.03])
    img = np.where(lab[m] >= 0, lab[m], -1)[None, :]
    sx.imshow(img + 1, aspect="auto", cmap=ListedColormap(["#ffffff", COL[0], COL[1], COL[2]]), vmin=0, vmax=3,
              extent=[hh[0], hh[-1] + 36 / 3600, 0, 1], interpolation="nearest")
    sx.set_xlim(7, 21); sx.set_yticks([]); sx.set_xticks([])
    sx.text(6.95, 0.5, "判定", ha="right", va="center", fontsize=10.5)
    z0, z1, zend = "09:00", "09:36", "09:50"
    i0 = int(np.where((d == day) & (sec >= hm(z0)))[0][0])
    i1 = int(np.where((d == day) & (sec >= hm(z1)))[0][0])
    bx = fig.add_axes([0.06, 0.08, 0.55, 0.36])
    tz = sec[i0:i1 + L] / 3600
    bx.plot(tz, X[LINK].values[i0:i1 + L], color="#9aa7b5", lw=0.8)
    bx.scatter(tz, X[LINK].values[i0:i1 + L], s=10, color="#555555", zorder=3)
    bx.set_ylabel("RSSI（dBm）", fontsize=11)
    ylo, yhi = bx.get_ylim()
    span = yhi - ylo
    picks = list(range(i0, i1 + 1, 4))
    bx.set_ylim(ylo - span * (0.25 + 0.16 * len(picks)), yhi)
    bx.set_yticks([y for y in range(-100, -50, 5) if ylo <= y <= yhi])
    bx.spines["left"].set_bounds(ylo, yhi)
    for r, i in enumerate(picks):
        y = ylo - span * 0.2 - r * span * 0.16
        s0, s1 = sec[i] / 3600, (sec[i] + (L - 1) * 36) / 3600
        c = COL[int(lab[i])] if lab[i] >= 0 else "#ffffff"
        bx.plot([s0, s1], [y, y], color=c, lw=6, solid_capstyle="butt")
        bx.plot([s0], [y], "|", color="#111111", ms=9)
        bx.text(s1 + 0.004, y, f"{clock_s(sec[i])} から：{v[i]:.2f} dB → {NAME[int(lab[i])]}", va="center", fontsize=9)
    bx.set_xlim(hm(z0) / 3600, hm(zend) / 3600 + 0.12)
    ticks = list(range(hm(z0), hm(zend) + 1, 300))
    bx.set_xticks([x / 3600 for x in ticks])
    bx.set_xticklabels([f"{x // 3600}:{x % 3600 // 60:02d}" if k % 2 == 0 else "" for k, x in enumerate(ticks)], fontsize=9.5)
    bx.set_title(f"(b) 拡大 {z0}〜{zend}（1 限の最初）：上＝生の RSSI、下＝窓（横棒 1 本＝10 分の窓。4 個おき＝2 分 24 秒おきに表示、色＝判定）",
                 fontsize=12, loc="left", pad=10)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    cx = fig.add_axes([0.66, 0.08, 0.31, 0.36]); cx.axis("off"); cx.set_xlim(0, 1); cx.set_ylim(0, 1)
    cx.text(0, 0.97, "決め方（すべての窓で同じ）", fontsize=13, va="top")
    rows = [(2, f"SD が 1.1T（{up:.2f} dB）より大きい", "反応あり"), (1, f"T（{T:.2f} dB）〜1.1T", "どちらとも言えない"),
            (0, f"T（{T:.2f} dB）以下", "反応なし")]
    for r, (k, cond, nm) in enumerate(rows):
        y = 0.78 - r * 0.17
        cx.add_patch(plt.Rectangle((0, y - 0.05), 0.07, 0.1, fc=COL[k], ec="none"))
        cx.text(0.1, y, f"{cond} → {nm}", fontsize=12, va="center")
    q = lab[m]
    cx.text(0, 0.22, f"11/24 7:00〜21:00 の {m.sum()} 窓のうち\n反応あり {np.mean(q == 2):.0%}・どちらとも {np.mean(q == 1):.0%}・"
                     f"反応なし {np.mean(q == 0):.0%}", fontsize=11, va="center", color="#333333", linespacing=1.6)
    cx.text(0, 0.03, "窓は 36 秒（1 サンプル）ずつずらすので、\n隣どうしの窓は 16/17 が重なっている。", fontsize=10.5, va="bottom",
            color="#555555", linespacing=1.5)
    fig.text(0.06, 0.975, f"④ 比べて決める：リンク {arrow_name(LINK)} の 1 日（11/24 火）", fontsize=15, va="top")
    fig.text(0.06, 0.94, "時間割は判定に使っていない（青い帯は読むときの目印）。それでも授業の時間・休み時間に合わせて「反応あり」が出ている。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_w4_compare")
    note(f"[compare] {LINK} 11/24 7-21: windows {m.sum()}, reaction {np.mean(q == 2):.1%}, unsure {np.mean(q == 1):.1%}, "
         f"none {np.mean(q == 0):.1%}, no data {np.mean(q < 0):.1%}")
    # the zoom in words: runs of labels between 9:00 and 9:50
    mm = (d == day) & (sec >= hm("09:00")) & (sec < hm("09:50"))
    runs, cur = [], None
    for s_, l_ in zip(sec[mm], lab[mm]):
        if cur is None or l_ != cur[2]:
            cur = [s_, s_, l_]; runs.append(cur)
        else:
            cur[1] = s_
    note(f"[compare] {LINK} 11/24 9:00-9:50 runs (window start): "
         + "; ".join(f"{clock_s(a)}-{clock_s(b)} {NAME[int(l_)]}" for a, b, l_ in runs))
    for s_ in ("07:39:50", "07:40:26", "07:42:14", "07:43:26", "07:46:26", "07:47:02"):
        h_, mi, se = map(int, s_.split(":"))
        i = int(np.where((d == day) & (sec == h_ * 3600 + mi * 60 + se))[0][0])
        note(f"[example] {LINK} 11/24 window {s_}: SD {v[i]:.3f} dB -> {NAME[int(lab[i])]}")
    for day_, s_ in (("2026-11-22", "10:35"), ("2026-11-24", "10:35"), ("2026-11-24", "10:40")):
        i = int(np.where((d == day_) & (sec >= hm(s_)))[0][0])
        note(f"[example] {LINK} {day_} window {clock_s(sec[i])}: SD {v[i]:.3f} dB -> {NAME[int(lab[i])]}")


# ------------------------------------------------------------------ 5: week
def fig_week(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    T, j = link_T(Dt, LINK)
    v = Dt["V"][:, j]
    lab = Dt["J"]["lab"][:, j]
    d, sec = Dt["d"], Dt["sec"]
    days = J4.WE + J4.CLS
    names = ["11/21（土）", "11/22（日）", "11/23（月・祝）授業あり", "11/24（火）", "11/25（水）", "11/26（木）", "11/27（金）"]
    fig, axes = plt.subplots(7, 1, figsize=(15, 12), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.9, bottom=0.05, hspace=0.25)
    for ax, day, nm in zip(axes, days, names):
        m = d == day
        if day not in J4.WE:
            for a, b in PERIODS:
                ax.axvspan(hm(a) / 3600, hm(b) / 3600, color="#e6eef8", lw=0, zorder=0)
        else:
            ax.axvspan(9, hm("18:40") / 3600, color="#e3f3ea", lw=0, zorder=0)
        hh = sec[m] / 3600
        for k in (0, 1, 2):
            mk = lab[m] == k
            ax.scatter(hh[mk], v[m][mk], s=3, color=COL[k], zorder=3)
        Td = float(Dt["J"]["T_" + day][j]) if day in J4.WE else T
        if day in J4.WE:
            mref = Dt["m_we"] & (d != day) & np.isfinite(v)
            chk = float(np.percentile(v[mref], J4.Q))
            note(f"[week] {LINK} T without {day}: {Td:.3f} dB (recomputed {chk:.3f})")
        ax.axhline(Td, color="#c2410c", lw=1.2); ax.axhline(J4.MARGIN * Td, color="#c2410c", lw=0.8, ls="--")
        db_axis(ax, 0.25, 12, None)
        ax.set_yticks([0.3, 1, 4]); ax.set_yticklabels(["0.3", "1", "4"], fontsize=9)
        q = lab[m]
        ax.text(-0.035, 0.5, f"{nm}\n反応あり {np.mean(q[q >= 0] == 2):.0%}", transform=ax.transAxes, ha="right", va="center", fontsize=10.5)
        ax.set_xlim(0, 24)
    axes[-1].set_xticks(range(0, 25, 2)); axes[-1].set_xticklabels([f"{h}時" for h in range(0, 25, 2)], fontsize=10)
    fig.text(0.16, 0.975, f"同じリンク（{arrow_name(LINK)}）の 1 週間：縦軸＝10 分の揺れ SD（dB）、赤線＝T（実線）と 1.1T（点線）", fontsize=15, va="top")
    fig.text(0.16, 0.945, "緑の帯＝T をつくった時間（土日の昼。土日の日は、もう片方の日の昼だけで T をつくり直して判定。土日の赤線はその T）。青の帯＝授業。点の色＝判定"
                          "（灰＝反応なし、薄橙＝どちらとも、濃い橙＝反応あり）。", fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_w5_week")
    for day in days:
        q = lab[d == day]
        note(f"[week] {LINK} {day}: reaction {np.mean(q[q >= 0] == 2):.1%}")
    m6 = np.isin(d, J4.CLS) & (sec >= 6 * 3600) & (sec < 7 * 3600)
    q = lab[m6]
    note(f"[week] {LINK} class days 6:00-7:00 (window start): reaction {np.mean(q[q >= 0] == 2):.1%}")


# ------------------------------------------------------------------ 6: T of every link
def fig_T_all(Dt):
    import matplotlib.pyplot as plt
    from common import save
    from matplotlib.ticker import MaxNLocator
    setup_font()
    J = Dt["J"]
    T = J["T"].astype(float)
    links = Dt["links"]
    d, sec = Dt["d"], Dt["sec"]
    same = np.array([M.NODES[int(a)]["floor"] == M.NODES[int(b)]["floor"] for a, b in (lk.split("-") for lk in links)])
    fig = plt.figure(figsize=(15, 10.2))
    ax = fig.add_axes([0.07, 0.56, 0.9, 0.3])
    m = (d == "2026-11-24") & (sec >= 7 * 3600) & (sec < 21 * 3600)
    for a, b in PERIODS:
        ax.axvspan(hm(a) / 3600, hm(b) / 3600, color="#e6eef8", lw=0, zorder=0)
    shares = {}
    for lk, c in ((LINK, "#c2410c"), (OTHER, "#555555")):
        Tk, j = link_T(Dt, lk)
        ax.plot(sec[m] / 3600, Dt["V"][m, j], color=c, lw=0.8, label=f"{arrow_name(lk)}（T {Tk:.2f} dB）")
        ax.axhline(Tk, color=c, lw=1.6)
        ax.axhline(J4.MARGIN * Tk, color=c, lw=0.9, ls="--")
        q = J["lab"][m, j]
        shares[lk] = np.mean(q[q >= 0] == 2)
    db_axis(ax, 0.25, 12, "SD（dB）")
    ax.set_xlim(7, 21)
    ax.set_xticks(range(7, 22)); ax.set_xticklabels([f"{h}:00" for h in range(7, 22)], fontsize=9.5)
    ax.legend(fontsize=10.5, frameon=False, loc="upper right", ncol=2)
    ax.set_title(f"(a) 11/24（火）の 2 本のリンク。実線＝それぞれの T、点線＝1.1T。{arrow_name(OTHER)}（2F の中央の廊下 → 4F の中央の廊下）は"
                 f"人がいなくても よく揺れるので、T も高い", fontsize=12, loc="left")
    bx = fig.add_axes([0.07, 0.08, 0.9, 0.34])
    bins = np.logspace(np.log2(0.45), np.log2(5), 36, base=2)
    bx.hist([T[same], T[~same]], bins=bins, stacked=True, color=["#257de0", "#f4a259"],
            label=[f"同じ階のリンク（{same.sum()} 本）", f"階をまたぐリンク（{(~same).sum()} 本）"])
    bx.set_xscale("log", base=2)
    xt = [0.5, 0.7, 1, 1.5, 2, 3, 4, 5]
    bx.set_xticks(xt); bx.set_xticklabels([f"{x:g}" for x in xt]); bx.minorticks_off()
    med = float(np.median(T))
    bx.axvline(med, color="#111111", lw=1.2, ls="--")
    bx.text(med * 0.97, bx.get_ylim()[1] * 0.92, f"真ん中（中央値）{med:.2f} dB", fontsize=11, ha="right")
    for lk, c in ((LINK, "#c2410c"), (OTHER, "#555555")):
        Tk, _ = link_T(Dt, lk)
        bx.annotate(f"{arrow_name(lk)}：{Tk:.2f} dB", xy=(Tk, 0.3), xytext=(Tk * 1.12, bx.get_ylim()[1] * 0.62), fontsize=11,
                    color=c, arrowprops=dict(arrowstyle="->", color=c))
    bx.set_xlabel("T（dB）", fontsize=11); bx.set_ylabel("リンクの数", fontsize=11)
    bx.yaxis.set_major_locator(MaxNLocator(integer=True))
    bx.legend(fontsize=10, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title("(b) 165 本のリンクそれぞれの T", fontsize=12.5, loc="left")
    fig.text(0.07, 0.975, "T はリンクごとに別々：そのリンク自身の「土日の昼」の揺れから決める", fontsize=15, va="top")
    fig.text(0.07, 0.94, "人がいなくても揺れやすいリンクは T が高く、あまり揺れないリンクは T が低い。"
                         "どのリンクも自分の線で比べるので、リンクどうしで揺れの大きさをそろえる必要はない。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_w6_T_all")
    note(f"[T all] median {med:.3f} dB, quartiles {np.percentile(T, 25):.2f}-{np.percentile(T, 75):.2f} dB, min {T.min():.2f}, "
         f"max {T.max():.2f}; same floor {same.sum()} links median {np.median(T[same]):.2f} dB, between floors {(~same).sum()} links "
         f"median {np.median(T[~same]):.2f} dB")
    for lk in (LINK, OTHER):
        Tk, _ = link_T(Dt, lk)
        note(f"[T all] {lk}: T {Tk:.3f} dB, 1.1T {J4.MARGIN * Tk:.3f} dB; 11/24 7-21 reaction {shares[lk]:.1%}")


def main():
    Dt = data()
    LINES.clear()
    fig_flow()
    fig_what(Dt)
    fig_window(Dt)
    fig_make_T(Dt)
    fig_compare(Dt)
    fig_week(Dt)
    fig_T_all(Dt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
