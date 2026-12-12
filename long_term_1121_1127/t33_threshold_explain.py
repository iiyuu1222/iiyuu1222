# -*- coding: utf-8 -*-
"""
Task 33: the threshold judgement explained step by step on ONE link (13 -> 9: sent by node 13 in 5351 on 3F, received by
node 9 in 5251 on 2F, straight below). RSSI sheet only. Same method as t26 / t30 (10-min windows of 17 samples, moved by
one sample (36 s), stamped at the FIRST sample, SD ratio, T = 99th percentile of the no-class windows, reaction above 1.1 T).

Figures
  fig_th0_flow      the whole procedure in five boxes
  fig_th1_what      what a threshold is (a thermometer, then our numbers)
  fig_th2_window    step 1: raw RSSI and the SD of one 10-min window (Sunday vs Tuesday, same clock time)
  fig_th3_ratio     step 2: divide by the link's usual SD (and why: two links with different usual SDs)
  fig_th4_make_T    step 3: which windows build T, and how T is read off (99th percentile) - plus 1.1 T
  fig_th5_compare   step 4: compare every window of 11/24 with T and 1.1 T; a zoom shows the windows moving by 36 s
  fig_th6_week      the same link over the whole week
  fig_th7_T_all     T of all 165 links
Numbers: t33_threshold_numbers.txt
This is the EARLIER five-step explanation (with "divide by the usual SD"). It rebuilds that judgement itself from t26
(old_judgement), because the heat maps now use the four-step judgement of t34 (explained by t35_threshold_4steps.py).
Run: python t33_threshold_explain.py
"""
import os
import numpy as np
import pandas as pd

import t24_doc_figs as D                      # sets mlfeat.ALIGN = "start"
import mlfeat
import t29_map as M
import t30_heat as H
from common import load_rssi, category, HERE
from mlfeat import roll, covered

LINK = "13-9"
OTHER = "8-6"
L = 17
OUT = os.path.join(HERE, "t33_threshold_numbers.txt")
LINES = []
COL = {0: "#bdbdbd", 1: "#f6b98c", 2: "#c2410c"}
NAME = {0: "反応なし", 1: "どちらとも言えない", 2: "反応あり"}
BLUE = "#257de0"
PERIODS = [("09:00", "10:40"), ("10:50", "12:30"), ("13:20", "15:00"), ("15:10", "16:50"), ("17:00", "18:40")]


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:]) * 60


def clock_s(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def arrow_name(lk):
    a, b = lk.split("-")
    return f"{a}→{b}"


def old_judgement():
    """the five-step judgement as the earlier t30 cached it: labels of t26 (17 samples, sd, 99th percentile) and
    v = log2 of the SD divided by the link's weekend-daytime median SD, T on the same scale"""
    import t26_short_windows as S26
    t, X, links, d, sec, res = S26.run()
    r = res[(17, "sd", 99)]
    lab = np.where(np.isfinite(r["lab"]), r["lab"], -1).astype(np.int8)
    tt = pd.DatetimeIndex(t)
    v = S26.indicators(X, links, 17, category(tt) == "weekend_day")["sd"].astype(np.float32)
    return dict(t=np.asarray(tt.values, "datetime64[s]"), d=np.asarray(d, dtype="U10"), sec=np.asarray(sec, np.int32),
                links=np.asarray(links, dtype="U8"), lab=lab, v=v, T=np.asarray(r["T"], np.float32))


def data():
    t, X = load_rssi()
    J = old_judgement()
    links = [str(x) for x in J["links"]]
    tt = pd.DatetimeIndex(t)
    ref = category(tt) == "weekend_day"
    S = roll(X[links], L, 5).std().clip(lower=0.3)
    base = S[ref].median()
    d, sec = J["d"], J["sec"]
    lo, hi = covered(sec, L)
    inside = lambda a, b: (lo >= a) & (hi < b)
    m_ev = np.isin(d, H.CLS) & inside(19 * 3600, hm("20:30"))
    m_we = np.isin(d, H.WE) & inside(9 * 3600, hm("18:40"))
    return dict(t=tt, X=X, J=J, links=links, S=S, base=base, d=d, sec=sec, ref_win=m_ev | m_we, m_ev=m_ev, m_we=m_we)


def setup_font():
    M._font()


# ------------------------------------------------------------------ 0: the flow
def fig_flow():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from common import save
    setup_font()
    fig = plt.figure(figsize=(16, 3.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
    boxes = [("① 測る", "2 台のノードの間の\n電波の強さ（RSSI）を\n36 秒ごとに記録", "#eef4fb"),
             ("② 10 分の窓で\nばらつきを出す", "17 個の値の SD（標準偏差）\n人が動くと電波が揺れて\nSD が大きくなる", "#eef4fb"),
             ("③ いつもの揺れで割る", "SD ÷ そのリンクの\n「土日の昼の SD の中央値」\n＝ いつもの何倍か", "#eef4fb"),
             ("④ 閾値 T をつくる", "授業のない時間の窓\n（土日の昼・平日の夜）で\n上から 1 % の値 ＝ T", "#fdf0e6"),
             ("⑤ 比べて決める", "T 以下 → 反応なし\nT〜1.1T → どちらとも\n1.1T より上 → 反応あり", "#fdf0e6")]
    w, gap = 17.2, 2.5
    for i, (head, body, fc) in enumerate(boxes):
        x = 1.5 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 3), w, 23, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#9aa7b5", lw=1.2))
        ax.text(x + w / 2, 21.0, head, ha="center", va="center", fontsize=15, color="#1c1c1c")
        ax.text(x + w / 2, 10.0, body, ha="center", va="center", fontsize=11.5, color="#333333", linespacing=1.6)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.2, 14.5), xytext=(x + w + 0.6, 14.5),
                        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.6, mutation_scale=18))
    ax.text(1.5, 28.4, "閾値による判定の流れ（リンク 1 本ずつ、10 分の窓 1 つずつ）", fontsize=15, va="center")
    ax.text(60.5, 1.0, "④⑤ で使う「授業がない時間」は時間割から選ぶ。判定そのもの（⑤）は時間割を見ずに、すべての窓で行う。",
            fontsize=10, color="#555555", ha="center")
    save(fig, "fig_th0_flow")


# ------------------------------------------------------------------ 1: what a threshold is
def fig_what(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    J = Dt["J"]; j = Dt["links"].index(LINK)
    T = 2 ** J["T"][j]; up = T * 1.1
    v = 2 ** J["v"][:, j].astype(float)
    ref = v[Dt["ref_win"] & np.isfinite(v)]
    d, sec = Dt["d"], Dt["sec"]
    lo, hi = covered(sec, L)
    cls = np.zeros(len(d), bool)
    for a, b in PERIODS[:4]:
        cls |= (d == "2026-11-24") & (lo >= hm(a)) & (hi < hm(b))
    brk = (d == "2026-11-24") & (np.abs(sec - hm("10:40")) <= 300) | (d == "2026-11-24") & (np.abs(sec - hm("15:00")) <= 300) \
        | (d == "2026-11-24") & (np.abs(sec - hm("16:50")) <= 300)
    fig = plt.figure(figsize=(16, 6.6))
    # (a) thermometer
    ax = fig.add_axes([0.04, 0.12, 0.26, 0.72])
    ax.set_xlim(0, 1); ax.set_ylim(35.5, 39.2)
    ax.axhspan(35.5, 37.5, color="#eef0f2"); ax.axhspan(37.5, 39.2, color="#fde3d3")
    ax.axhline(37.5, color="#c2410c", lw=2.5)
    ax.text(0.03, 37.56, "37.5 ℃ ＝ 閾値（境目の線）", fontsize=12.5, color="#c2410c", va="bottom")
    ax.text(0.5, 38.6, "熱がある\n（いつもと違う）", ha="center", va="center", fontsize=13)
    ax.text(0.5, 35.85, "平熱（いつも通り）", ha="center", va="center", fontsize=13, color="#444444")
    rng = np.random.default_rng(3)
    ax.scatter(rng.uniform(0.1, 0.9, 14), rng.normal(36.5, 0.25, 14), s=40, color="#888888", zorder=5)
    ax.scatter([0.3, 0.62], [38.1, 38.3], s=60, color="#c2410c", zorder=5)
    ax.set_xticks([]); ax.set_ylabel("体温（℃）", fontsize=11)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) 身近な例：体温計", fontsize=13, loc="left")
    # (b) our data
    bx = fig.add_axes([0.40, 0.12, 0.57, 0.72])
    groups = [("授業のない時間\n（T をつくった窓）", ref, "#888888"), ("11/24 授業中\n（1〜4 限）", v[cls & np.isfinite(v)], BLUE),
              ("11/24 休み時間\n（またぐ窓）", v[brk & np.isfinite(v)], "#c2410c")]
    for k, (nm, vals, c) in enumerate(groups):
        x = k + rng.uniform(-0.28, 0.28, len(vals))
        bx.scatter(x, vals, s=6 if len(vals) > 500 else 14, color=c, alpha=0.45 if len(vals) > 500 else 0.75, lw=0)
        bx.text(k, 0.45, nm, ha="center", va="top", fontsize=11)
        above = np.mean(vals > up)
        bx.text(k + 0.33, np.nanmax(vals) if k else T * 1.6, f"1.1T より上\n{above:.0%}", fontsize=10.5, va="center", color=c)
    bx.set_yscale("log")
    bx.set_ylim(0.5, 40)
    bx.set_yticks([0.5, 1, 2, 4, 8, 16, 32]); bx.set_yticklabels(["0.5 倍", "1 倍", "2 倍", "4 倍", "8 倍", "16 倍", "32 倍"], fontsize=10)
    bx.set_xlim(-0.6, 2.75); bx.set_xticks([])
    bx.axhline(T, color="#c2410c", lw=2.2)
    bx.axhline(up, color="#c2410c", lw=1.2, ls="--")
    bx.axhspan(T, up, color="#f6b98c", alpha=0.35, lw=0)
    bx.text(2.73, T * 0.97, f"T = {T:.2f} 倍", ha="right", va="top", fontsize=12, color="#c2410c")
    bx.text(2.73, up * 1.03, f"1.1T = {up:.2f} 倍", ha="right", va="bottom", fontsize=10.5, color="#c2410c")
    bx.set_ylabel("揺れの大きさ（いつもの何倍か）", fontsize=11)
    for sp in ("top", "right", "bottom"):
        bx.spines[sp].set_visible(False)
    bx.set_title(f"(b) この研究の場合：リンク {arrow_name(LINK)}（5351 の 13 → 真下の 5251 の 9）の 10 分の窓 1 つ 1 つ", fontsize=13, loc="left")
    fig.text(0.04, 0.97, "そもそも閾値（しきいち）とは：「この線より上なら いつもと違う」と決めた境目の値", fontsize=16, va="top")
    fig.text(0.04, 0.915, "体温なら 37.5 ℃。この研究では「電波の揺れが いつもの何倍か」に線を引く。"
                          "線は、人がいないはずの時間の揺れから決める（線の引き方は ③〜④）。", fontsize=11, va="top", color="#444444")
    save(fig, "fig_th1_what")
    note(f"[what] {LINK}: T {T:.3f}x, 1.1T {up:.3f}x; reference windows {len(ref)}, above 1.1T {np.mean(ref > up):.2%}; "
         f"11/24 class 1-4 above {np.mean(groups[1][1] > up):.1%} (n {len(groups[1][1])}); breaks above {np.mean(groups[2][1] > up):.1%} (n {len(groups[2][1])})")


# ------------------------------------------------------------------ 2: one window
def fig_window(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    t, X = Dt["t"], Dt["X"]
    x = X[LINK].values
    S = Dt["S"][LINK].values
    base = Dt["base"][LINK]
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
        mu, sd = np.nanmean(vals), max(np.nanstd(vals, ddof=1), 0.3)
        ax.axvspan(hw[0], hw[-1], color="#fde3d3", zorder=0)
        ax.scatter(hw, vals, s=30, color="#c2410c", zorder=4)
        ax.fill_between([hw[0], hw[-1]], mu - sd, mu + sd, color="#c2410c", alpha=0.15, zorder=1)
        ax.hlines(mu, hw[0], hw[-1], color="#c2410c", lw=1.2, zorder=3)
        ratio = S[i0] / base
        ax.set_ylim(-88, -61)
        ax.annotate(f"この 10 分（17 個）の ばらつき\nSD ＝ {S[i0]:.2f} dB ＝ いつもの {ratio:.1f} 倍", xy=(hw[0], mu - sd),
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
        note(f"[window] {lab} 10:35 window of {LINK}: SD {S[i0]:.3f} dB, base {base:.3f} dB, ratio {ratio:.2f}x")
    fig.text(0.07, 0.975, f"① ② 生の電波の強さ（RSSI）と、10 分の窓のばらつき（リンク {arrow_name(LINK)}、同じ時刻の日曜と火曜）",
             fontsize=15, va="top")
    fig.text(0.07, 0.935, "黒い点＝36 秒ごとの RSSI。赤い帯＝10:35 から始まる 10 分の窓（17 個）。帯の中の薄い赤＝平均 ± SD。"
                          "人が通ると電波がさえぎられたり反射したりして、値が上下にばらつく。", fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_th2_window")


# ------------------------------------------------------------------ 3: ratio
def fig_ratio(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    t, S, base = Dt["t"], Dt["S"], Dt["base"]
    d = Dt["d"]
    fig = plt.figure(figsize=(15, 8.6))
    days = H.WE + H.CLS
    ax = fig.add_axes([0.07, 0.525, 0.9, 0.3])
    hrs = np.array([days.index(a) * 24 + s / 3600 for a, s in zip(d, Dt["sec"])])
    for k in range(7):
        if days[k] in H.WE:
            ax.axvspan(k * 24 + 9, k * 24 + 18, color="#e6eef8", lw=0, zorder=0)
    ax.plot(hrs, S[LINK].values, color="#555555", lw=0.5)
    ax.axhline(base[LINK], color=BLUE, lw=2)
    ax.text(2, base[LINK] * 0.72, f"いつもの SD ＝ 土日の昼（青い帯）の SD の中央値 ＝ {base[LINK]:.2f} dB  → これを「1 倍」とする",
            fontsize=11.5, color=BLUE, va="top")
    ax.set_yscale("log"); ax.set_ylim(0.2, 12)
    ax.set_yticks([0.3, 1, 3, 10]); ax.set_yticklabels(["0.3", "1", "3", "10"])
    ax.set_ylabel("10 分の SD（dB）", fontsize=11)
    sec2 = ax.secondary_yaxis("right", functions=(lambda y: y / base[LINK], lambda r: r * base[LINK]))
    sec2.set_yticks([1, 2, 4, 8, 16, 32]); sec2.set_yticklabels(["1 倍", "2 倍", "4 倍", "8 倍", "16 倍", "32 倍"])
    ax.set_xticks([k * 24 + 12 for k in range(7)])
    ax.set_xticklabels(["11/21（土）", "11/22（日）", "11/23（月・祝）", "11/24（火）", "11/25（水）", "11/26（木）", "11/27（金）"], fontsize=10)
    for k in range(1, 7):
        ax.axvline(k * 24, color="#cccccc", lw=0.8)
    ax.set_xlim(0, 168)
    ax.set_title(f"(a) リンク {arrow_name(LINK)} の 10 分の SD を 1 週間ぶん（左の目盛り＝dB、右の目盛り＝いつもの何倍か）",
                 fontsize=12.5, loc="left")
    # (b) why divide
    bx = fig.add_axes([0.07, 0.08, 0.42, 0.33])
    m = d == "2026-11-24"
    h24 = Dt["sec"][m] / 3600
    for lk, c in ((LINK, "#c2410c"), (OTHER, "#555555")):
        bx.plot(h24, S[lk].values[m], color=c, lw=0.8, label=f"{arrow_name(lk)}（いつもの SD {base[lk]:.2f} dB）")
        bx.axhline(base[lk], color=c, lw=1, ls="--")
    bx.set_yscale("log"); bx.set_ylim(0.2, 12); bx.set_xlim(7, 21)
    bx.set_yticks([0.3, 1, 3, 10]); bx.set_yticklabels(["0.3", "1", "3", "10"])
    bx.set_ylabel("SD（dB）", fontsize=11); bx.set_xlabel("11/24（火）の時刻", fontsize=10)
    bx.legend(fontsize=9.5, frameon=False, loc="upper right")
    bx.set_title("(b) そのままの SD（点線＝それぞれの「いつも」）", fontsize=12, loc="left")
    cx = fig.add_axes([0.55, 0.08, 0.42, 0.33])
    for lk, c in ((LINK, "#c2410c"), (OTHER, "#555555")):
        cx.plot(h24, S[lk].values[m] / base[lk], color=c, lw=0.8, label=arrow_name(lk))
    cx.axhline(1, color="#888888", lw=1, ls="--")
    cx.set_yscale("log"); cx.set_ylim(0.4, 40); cx.set_xlim(7, 21)
    cx.set_yticks([0.5, 1, 2, 4, 8, 16, 32]); cx.set_yticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
    cx.set_ylabel("いつもの何倍か", fontsize=11); cx.set_xlabel("11/24（火）の時刻", fontsize=10)
    cx.legend(fontsize=9.5, frameon=False, loc="upper right")
    cx.set_title("(c) いつもの SD で割ったもの（同じ物差しで比べられる）", fontsize=12, loc="left")
    fig.text(0.07, 0.975, "③ いつもの揺れで割る：「いつもの何倍揺れたか」にそろえる", fontsize=15, va="top")
    fig.text(0.07, 0.935, f"リンクごとに、もともとの揺れ方がちがう（{arrow_name(OTHER)} はいつも {base[OTHER]:.1f} dB くらい揺れているが、"
                          f"{arrow_name(LINK)} は {base[LINK]:.1f} dB しか揺れない）。\nそのままでは比べられないので、そのリンクの「いつもの SD」で割る。"
                          "1 倍＝いつも通り、3 倍＝いつもの 3 倍揺れた。", fontsize=10.5, va="top", color="#444444", linespacing=1.5)
    save(fig, "fig_th3_ratio")
    note(f"[ratio] base {LINK} {base[LINK]:.3f} dB, {OTHER} {base[OTHER]:.3f} dB; base over all 165 links median {base.median():.3f} dB")


# ------------------------------------------------------------------ 4: making T
def fig_make_T(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    J = Dt["J"]; j = Dt["links"].index(LINK)
    T = 2 ** J["T"][j]; up = 1.1 * T
    v = 2 ** J["v"][:, j].astype(float)
    refm = Dt["ref_win"] & np.isfinite(v)
    ref = np.sort(v[refm])[::-1]
    n = len(ref)
    above = int((ref > T).sum())                 # windows above T (T lies between rank above and above + 1)
    fig = plt.figure(figsize=(16, 9.4))
    # (a) calendar
    ax = fig.add_axes([0.06, 0.53, 0.42, 0.32])
    days = H.WE + H.CLS
    names = ["11/21（土）", "11/22（日）", "11/23（月・祝）", "11/24（火）", "11/25（水）", "11/26（木）", "11/27（金）"]
    for r, day in enumerate(days):
        y = 6 - r
        ax.add_patch(plt.Rectangle((0, y + 0.15), 24, 0.7, fc="#f4f4f4", ec="none"))
        if day in H.WE:
            ax.add_patch(plt.Rectangle((9, y + 0.15), hm("18:40") / 3600 - 9, 0.7, fc="#2f9e6e", ec="none"))
        else:
            for a, b in PERIODS:
                ax.add_patch(plt.Rectangle((hm(a) / 3600, y + 0.15), (hm(b) - hm(a)) / 3600, 0.7, fc="#cfdcec", ec="none"))
            ax.add_patch(plt.Rectangle((19, y + 0.15), 1.5, 0.7, fc="#2f9e6e", ec="none"))
        ax.text(-0.4, y + 0.5, names[r], ha="right", va="center", fontsize=10.5)
    ax.set_xlim(0, 24); ax.set_ylim(0, 7.1)
    ax.set_xticks(range(0, 25, 3)); ax.set_xticklabels([f"{h}時" for h in range(0, 25, 3)], fontsize=9.5)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) T をつくる窓（緑）：授業がなく、人がほとんどいないはずの時間", fontsize=12.5, loc="left")
    ax.text(0, -1.25, "緑＝土日の 9:00〜18:40 と、授業日の夜 19:00〜20:30（この中にすっぽり入る 10 分の窓だけ）。"
                      "\n薄い青＝授業（1〜5 限、参考）。夜中 0〜6 時は使っていない（確認用にとってある）。",
            fontsize=10, color="#444444", va="top", linespacing=1.5)
    # (b) histogram
    bx = fig.add_axes([0.56, 0.53, 0.41, 0.32])
    bins = np.logspace(np.log2(0.6), np.log2(8), 50, base=2)
    bx.hist(ref, bins=bins, color="#2f9e6e", alpha=0.85)
    bx.set_xscale("log", base=2)
    bx.set_xticks([0.75, 1, 1.5, 2, 3, 4, 6, 8]); bx.set_xticklabels(["0.75", "1", "1.5", "2", "3", "4", "6", "8"])
    bx.axvline(T, color="#c2410c", lw=2.2); bx.axvline(up, color="#c2410c", lw=1.2, ls="--")
    yl = bx.get_ylim()[1]
    bx.text(T * 0.97, yl * 0.95, f"T = {T:.2f} 倍\n（これより大きい窓は\n全体の 1 %）", ha="right", va="top", fontsize=11, color="#c2410c")
    bx.text(up * 1.03, yl * 0.6, f"1.1T = {up:.2f} 倍", ha="left", fontsize=10.5, color="#c2410c")
    bx.set_xlabel("揺れの大きさ（いつもの何倍か）", fontsize=11); bx.set_ylabel("窓の数", fontsize=11)
    bx.text(up * 1.03, yl * 0.32, "ほとんどの窓は 1〜1.5 倍。\n（とびとびなのは RSSI が 1 dB 刻みのため。\n0.9 倍の山＝SD が 0.3 dB 未満の窓を\n0.3 dB にそろえたもの）",
            fontsize=9.5, color="#555555", va="top")
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title(f"(b) 緑の窓 {n:,} 個の値の分布（リンク {arrow_name(LINK)}）", fontsize=12.5, loc="left")
    # (c) sorted from the top
    cx = fig.add_axes([0.06, 0.08, 0.91, 0.3])
    top = 60
    cols = ["#c2410c" if val > T else "#2f9e6e" for val in ref[:top]]
    cx.bar(np.arange(1, top + 1), ref[:top], color=cols, width=0.8)
    cx.axhline(T, color="#c2410c", lw=1.8); cx.axhline(up, color="#c2410c", lw=1.0, ls="--")
    cx.annotate(f"{above} 番目と {above + 1} 番目の間 ＝ 上から 1 %（{n:,} 個 × 1 % ≒ {n / 100:.0f} 個）の位置 → T = {T:.2f} 倍",
                xy=(above + 0.5, T), xytext=(above + 4, ref[0] * 0.8),
                fontsize=11.5, color="#c2410c", arrowprops=dict(arrowstyle="->", color="#c2410c"))
    cx.set_xlim(0.3, top + 0.7); cx.set_xlabel("大きい方からの順位", fontsize=11); cx.set_ylabel("いつもの何倍か", fontsize=11)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.set_title(f"(c) 緑の窓を大きい順に並べた（上位 {top} 個だけ表示）。赤い棒＝T より大きい窓（人がいない時間でもたまにある大きな揺れ）",
                 fontsize=12.5, loc="left")
    fig.text(0.06, 0.975, "④ 閾値 T のつくり方：人がいないはずの時間の揺れを集めて、「その中でも めったに出ない大きさ」に線を引く",
             fontsize=15, va="top")
    fig.text(0.06, 0.935, "99 パーセンタイル＝小さい順に並べて 99 % の位置の値（上から 1 %）。いちばん大きい値（最大値）にしないのは、"
                          "人がいない時間でも まれに大きく揺れること（偶然の雑音）があるから。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_th4_make_T")
    note(f"[make T] {LINK}: reference windows with data {n} (evening {int((Dt['m_ev'] & np.isfinite(v)).sum())}, "
         f"weekend {int((Dt['m_we'] & np.isfinite(v)).sum())}); T {T:.3f}x between ranks {above} and {above + 1}; max {ref[0]:.2f}x; "
         f"windows above T {above}, above 1.1T {int((ref > up).sum())}")
    chk = np.nanpercentile(np.log2(ref), 99)
    note(f"  check: 99th percentile recomputed {2 ** chk:.4f}x vs cached {T:.4f}x")


# ------------------------------------------------------------------ 5: compare
def fig_compare(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    J = Dt["J"]; j = Dt["links"].index(LINK)
    T = 2 ** J["T"][j]; up = 1.1 * T
    v = 2 ** J["v"][:, j].astype(float)
    lab = J["lab"][:, j]
    d, sec, t, X = Dt["d"], Dt["sec"], Dt["t"], Dt["X"]
    day = "2026-11-24"
    m = (d == day) & (sec >= 7 * 3600) & (sec < 21 * 3600)
    fig = plt.figure(figsize=(16, 10.6))
    ax = fig.add_axes([0.06, 0.6, 0.91, 0.28])
    for a, b in PERIODS:
        ax.axvspan(hm(a) / 3600, hm(b) / 3600, color="#e6eef8", lw=0, zorder=0)
        ax.text((hm(a) + hm(b)) / 7200, 30, f"{PERIODS.index((a, b)) + 1} 限", ha="center", fontsize=10, color="#1d4e89")
    hh = sec[m] / 3600
    for k in (0, 1, 2):
        mk = lab[m] == k
        ax.scatter(hh[mk], v[m][mk], s=9, color=COL[k], label=NAME[k], zorder=3)
    ax.axhline(T, color="#c2410c", lw=1.8); ax.axhline(up, color="#c2410c", lw=1.0, ls="--")
    ax.text(20.95, T * 0.93, f"T {T:.2f} 倍", ha="right", va="top", fontsize=10.5, color="#c2410c")
    ax.text(20.95, up * 1.05, f"1.1T {up:.2f} 倍", ha="right", va="bottom", fontsize=10, color="#c2410c")
    ax.set_yscale("log"); ax.set_ylim(0.6, 40); ax.set_xlim(7, 21)
    ax.set_yticks([1, 2, 4, 8, 16, 32]); ax.set_yticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_ylabel("いつもの何倍か", fontsize=11)
    ax.set_xticks(range(7, 22)); ax.set_xticklabels([f"{h}:00" for h in range(7, 22)], fontsize=9.5)
    ax.legend(fontsize=10, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), markerscale=2.5, ncol=3)
    ax.set_title(f"(a) 11/24（火）7:00〜21:00 のすべての窓（点 1 つ＝10 分の窓 1 つ、窓の最初の時刻に置く）", fontsize=12.5, loc="left", pad=18)
    # label strip
    sx = fig.add_axes([0.06, 0.545, 0.91, 0.03])
    img = np.where(lab[m] >= 0, lab[m], -1)[None, :]
    from matplotlib.colors import ListedColormap
    sx.imshow(img + 1, aspect="auto", cmap=ListedColormap(["#ffffff", COL[0], COL[1], COL[2]]), vmin=0, vmax=3,
              extent=[hh[0], hh[-1] + 36 / 3600, 0, 1], interpolation="nearest")
    sx.set_xlim(7, 21); sx.set_yticks([]); sx.set_xticks([])
    sx.text(6.95, 0.5, "判定", ha="right", va="center", fontsize=10.5)
    # (b) zoom with moving windows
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
        bx.text(s1 + 0.004, y, f"{clock_s(sec[i])} から：{v[i]:.1f} 倍 → {NAME[int(lab[i])]}", va="center", fontsize=9)
    bx.set_xlim(hm(z0) / 3600, hm(zend) / 3600 + 0.12)
    ticks = list(range(hm(z0), hm(zend) + 1, 300))
    bx.set_xticks([x / 3600 for x in ticks])
    bx.set_xticklabels([f"{x // 3600}:{x % 3600 // 60:02d}" if k % 2 == 0 else "" for k, x in enumerate(ticks)], fontsize=9.5)
    bx.set_title(f"(b) 拡大 {z0}〜{zend}（1 限の最初）：上＝生の RSSI、下＝窓（横棒 1 本＝10 分の窓。4 個おき＝2 分 24 秒おきに表示、色＝判定）",
                 fontsize=12, loc="left", pad=10)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    # (c) the rule
    cx = fig.add_axes([0.66, 0.08, 0.31, 0.36]); cx.axis("off"); cx.set_xlim(0, 1); cx.set_ylim(0, 1)
    cx.text(0, 0.97, "決め方（すべての窓で同じ）", fontsize=13, va="top")
    rows = [(2, f"1.1T（{up:.2f} 倍）より大きい", "反応あり"), (1, f"T（{T:.2f} 倍）〜1.1T", "どちらとも言えない"),
            (0, f"T（{T:.2f} 倍）以下", "反応なし")]
    for r, (k, cond, nm) in enumerate(rows):
        y = 0.78 - r * 0.17
        cx.add_patch(plt.Rectangle((0, y - 0.05), 0.07, 0.1, fc=COL[k], ec="none"))
        cx.text(0.1, y, f"{cond} → {nm}", fontsize=12, va="center")
    q = lab[m]
    cx.text(0, 0.22, f"11/24 7:00〜21:00 の {m.sum()} 窓のうち\n反応あり {np.mean(q == 2):.0%}・どちらとも {np.mean(q == 1):.0%}・"
                     f"反応なし {np.mean(q == 0):.0%}", fontsize=11, va="center", color="#333333", linespacing=1.6)
    cx.text(0, 0.03, "窓は 36 秒（1 サンプル）ずつずらすので、\n隣どうしの窓は 16/17 が重なっている。", fontsize=10.5, va="bottom",
            color="#555555", linespacing=1.5)
    fig.text(0.06, 0.975, f"⑤ 比べて決める：リンク {arrow_name(LINK)} の 1 日（11/24 火）", fontsize=15, va="top")
    fig.text(0.06, 0.94, "時間割は判定に使っていない（青い帯は読むときの目印）。それでも授業の時間・休み時間に合わせて「反応あり」が出ている。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_th5_compare")
    note(f"[compare] {LINK} 11/24 7-21: windows {m.sum()}, reaction {np.mean(q == 2):.1%}, unsure {np.mean(q == 1):.1%}, "
         f"none {np.mean(q == 0):.1%}, no data {np.mean(q < 0):.1%}")


# ------------------------------------------------------------------ 6: week
def fig_week(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    J = Dt["J"]; j = Dt["links"].index(LINK)
    T = 2 ** J["T"][j]; up = 1.1 * T
    v = 2 ** J["v"][:, j].astype(float)
    lab = J["lab"][:, j]
    d, sec = Dt["d"], Dt["sec"]
    days = H.WE + H.CLS
    names = ["11/21（土）", "11/22（日）", "11/23（月・祝）授業あり", "11/24（火）", "11/25（水）", "11/26（木）", "11/27（金）"]
    fig, axes = plt.subplots(7, 1, figsize=(15, 12), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.9, bottom=0.05, hspace=0.25)
    for ax, day, nm in zip(axes, days, names):
        m = d == day
        if day not in H.WE:
            for a, b in PERIODS:
                ax.axvspan(hm(a) / 3600, hm(b) / 3600, color="#e6eef8", lw=0, zorder=0)
        else:
            ax.axvspan(9, hm("18:40") / 3600, color="#e3f3ea", lw=0, zorder=0)
        if day not in H.WE:
            ax.axvspan(19, 20.5, color="#e3f3ea", lw=0, zorder=0)
        hh = sec[m] / 3600
        for k in (0, 1, 2):
            mk = lab[m] == k
            ax.scatter(hh[mk], v[m][mk], s=3, color=COL[k], zorder=3)
        Td = T
        if day in H.WE:     # the weekend day is judged with T made without that day
            mref = (Dt["m_ev"] | (Dt["m_we"] & (d != day))) & np.isfinite(v)
            Td = 2 ** np.nanpercentile(np.log2(v[mref]), 99)
            note(f"[week] {LINK} T without {day}: {Td:.3f}x")
        ax.axhline(Td, color="#c2410c", lw=1.2); ax.axhline(1.1 * Td, color="#c2410c", lw=0.8, ls="--")
        ax.set_yscale("log"); ax.set_ylim(0.6, 40); ax.set_yticks([1, 4, 16]); ax.set_yticklabels(["1", "4", "16"], fontsize=9)
        q = lab[m]
        ax.text(-0.035, 0.5, f"{nm}\n反応あり {np.mean(q[q >= 0] == 2):.0%}", transform=ax.transAxes, ha="right", va="center", fontsize=10.5)
        ax.set_xlim(0, 24)
    axes[-1].set_xticks(range(0, 25, 2)); axes[-1].set_xticklabels([f"{h}時" for h in range(0, 25, 2)], fontsize=10)
    fig.text(0.16, 0.975, f"同じリンク（{arrow_name(LINK)}）の 1 週間：縦軸＝いつもの何倍か、赤線＝T（実線）と 1.1T（点線）", fontsize=15, va="top")
    fig.text(0.16, 0.945, "緑の帯＝T をつくった時間（土日は、その日を除いた残りで T をつくり直して判定。土日の赤線はその T）。青の帯＝授業。点の色＝判定"
                          "（灰＝反応なし、薄橙＝どちらとも、濃い橙＝反応あり）。", fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_th6_week")
    for day in days:
        q = lab[d == day]
        note(f"[week] {LINK} {day}: reaction {np.mean(q[q >= 0] == 2):.1%}")


# ------------------------------------------------------------------ 7: T of all links
def fig_T_all(Dt):
    import matplotlib.pyplot as plt
    from common import save
    setup_font()
    J = Dt["J"]
    T = 2 ** J["T"].astype(float)
    links = Dt["links"]
    same = np.array([M.NODES[int(a)]["floor"] == M.NODES[int(b)]["floor"] for a, b in (lk.split("-") for lk in links)])
    fig, ax = plt.subplots(figsize=(13, 5.4))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.8, bottom=0.13)
    bins = np.logspace(np.log2(1.2), np.log2(16), 36, base=2)
    ax.hist([T[same], T[~same]], bins=bins, stacked=True, color=["#257de0", "#f4a259"],
            label=[f"同じ階のリンク（{same.sum()} 本）", f"階をまたぐリンク（{(~same).sum()} 本）"])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1.5, 2, 3, 4, 6, 8, 12, 16]); ax.set_xticklabels(["1.5", "2", "3", "4", "6", "8", "12", "16"])
    med = np.median(T)
    ax.axvline(med, color="#111111", lw=1.2, ls="--")
    ax.text(med * 1.03, ax.get_ylim()[1] * 0.92, f"真ん中（中央値）{med:.2f} 倍", fontsize=11)
    j = links.index(LINK)
    ax.annotate(f"{arrow_name(LINK)}：{T[j]:.2f} 倍", xy=(T[j], 0.3), xytext=(T[j] * 1.25, ax.get_ylim()[1] * 0.6), fontsize=11,
                color="#c2410c", arrowprops=dict(arrowstyle="->", color="#c2410c"))
    ax.set_xlabel("T（いつもの何倍か）", fontsize=11); ax.set_ylabel("リンクの数", fontsize=11)
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=10, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        spn = ax.spines[sp]; spn.set_visible(False)
    fig.text(0.07, 0.96, "165 本のリンクそれぞれの T（閾値）", fontsize=15, va="top")
    fig.text(0.07, 0.9, "T はリンクごとに、そのリンク自身の「授業のない時間」の揺れから決める。人がいなくても揺れやすいリンクは T が高くなる。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_th7_T_all")
    note(f"[T all] median {med:.3f}x, quartiles {np.percentile(T, 25):.2f}-{np.percentile(T, 75):.2f}x, min {T.min():.2f}, max {T.max():.2f}; "
         f"same floor median {np.median(T[same]):.2f}, between floors median {np.median(T[~same]):.2f}")


def main():
    Dt = data()
    LINES.clear()
    fig_flow()
    fig_what(Dt)
    fig_window(Dt)
    fig_ratio(Dt)
    fig_make_T(Dt)
    fig_compare(Dt)
    fig_week(Dt)
    fig_T_all(Dt)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
