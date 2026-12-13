# -*- coding: utf-8 -*-
"""
Task 39: why the class-day evenings were dropped from T, and the control experiment (T from weekend NIGHTS only).
RSSI sheet only. Three judgements are compared; they differ only in the windows that make T (step 3):
  t34          weekend daytime 9:00-18:40 + class-day evenings 19:00-20:30 (the earlier version)
  t37 "day"    weekend daytime 9:00-18:40 only (MAIN)
  t37 "night"  weekend nights, Sat and Sun 19:00 -> 06:00 (CONTROL)

Figures
  fig_c0_evening   (a) class days, reaction share by half hour (T = weekend daytime), by where the link is;
                   (b) T per link, t34 against weekend daytime only
  fig_c1_T         T per link: weekend nights against weekend daytime
  fig_c2_profile   reaction share through the day (class days, weekend days) with the three T
  fig_c3_bands     maps for four time bands: T from weekend daytime (top) and from weekend nights (bottom)
Numbers: t39_control_numbers.txt (also how alike the two maps are)
Run: python t39_control_night.py
"""
import os
import numpy as np

import mlfeat
import t29_map as M
import t30_heat as H
import t31_patterns as P
import t34_judge_db as J4
import t37_judge_weekend as J7
from common import HERE

mlfeat.ALIGN = "start"

OUT = os.path.join(HERE, "t39_control_numbers.txt")
LINES = []
GCOL = {2: "#c2410c", 1: "#e9a23b", 0: "#257de0"}
GNAME = {2: "両端とも東側（研究室の近く）", 1: "片方が東側", 0: "どちらも東側でない"}
RCOL = {"t34": "#9a9a9a", "day": "#257de0", "night": "#2f9e6e"}
RNAME = {"t34": "前の版：土日の昼＋授業日の夜 19:00〜20:30", "day": "今回：土日の昼 9:00〜18:40 だけ",
         "night": "対照：土日の夜 19:00〜翌 6:00 だけ"}
hm = J4.hm


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def share(lab, m, cols=None):
    q = lab[m] if cols is None else lab[m][:, cols]
    q = q[q >= 0]
    return float(np.mean(q == 2)) if q.size else np.nan


def load_all():
    return {"t34": J4.load(), "day": J7.load("day"), "night": J7.load("night")}


# ------------------------------------------------------------------ 0: the evening
def fig_evening(JJ):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    Jd = JJ["day"]
    d, sec, lab = Jd["d"], Jd["sec"], Jd["lab"]
    grp = J7.link_groups(Jd["links"])
    fig = plt.figure(figsize=(16, 6.4))
    ax = fig.add_axes([0.05, 0.13, 0.5, 0.66])
    hh = np.arange(16, 24, 0.5)
    cls = np.isin(d, J4.CLS)
    ax.axvspan(19, 20.5, color="#fde3d3", lw=0, zorder=0)
    ax.text(19.75, 0.335, "前の版で T に\n使っていた時間", ha="center", va="top", fontsize=10.5, color="#c2410c")
    for g in (2, 1, 0):
        y = [share(lab, cls & (sec >= h * 3600) & (sec < (h + 0.5) * 3600), grp == g) for h in hh]
        ax.plot(hh + 0.25, y, "-o", color=GCOL[g], ms=4, lw=1.8, label=f"{GNAME[g]}（{(grp == g).sum()} 本）")
    we = np.isin(d, J4.WE) & (sec >= hm("09:00")) & (sec < hm("18:40"))
    base = share(lab, we)
    ax.axhline(base, color="#555555", lw=1, ls="--")
    ax.text(16.05, base / 1.12, f"土日の昼（もう片方の日の T で判定）{base:.1%}", ha="left", va="top", fontsize=10, color="#555555")
    ax.set_yscale("log"); ax.set_ylim(0.004, 0.4)
    yt = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    ax.set_yticks(yt); ax.set_yticklabels([f"{y:.0%}" if y >= 0.01 else "0.5%" for y in yt]); ax.minorticks_off()
    ax.set_xlim(16, 24); ax.set_xticks(range(16, 25)); ax.set_xticklabels([f"{h}:00" for h in range(16, 25)])
    ax.set_ylabel("反応ありの割合（縦軸は対数）", fontsize=11)
    ax.set_xlabel("窓の始まりの時刻（30 分ごと、授業日 11/23〜27 の平均）", fontsize=10.5)
    ax.legend(fontsize=10, frameon=False, loc="upper right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) 授業日の夕方〜夜の反応（T＝土日の昼）：夜になっても すぐには 0 にならない", fontsize=12.5, loc="left")
    bx = fig.add_axes([0.63, 0.13, 0.34, 0.66])
    T34, Td = JJ["t34"]["T"].astype(float), Jd["T"].astype(float)
    for g in (0, 1, 2):
        bx.scatter(T34[grp == g], Td[grp == g], s=18, color=GCOL[g], alpha=0.8, lw=0)
    lim = [0.35, 5]
    bx.plot(lim, lim, color="#555555", lw=1)
    bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(lim); bx.set_ylim(lim)
    tk = [0.5, 1, 2, 4]
    for a in (bx.xaxis, bx.yaxis):
        a.set_ticks(tk); a.set_ticklabels([f"{x:g}" for x in tk])
    bx.minorticks_off()
    bx.set_xlabel("前の版の T（土日の昼＋授業日の夜、dB）", fontsize=10.5)
    bx.set_ylabel("今回の T（土日の昼だけ、dB）", fontsize=10.5)
    r = Td / T34
    bx.text(0.37, 4.3, f"線より下＝T が下がったリンク\n全体：真ん中で {np.median(r):.2f} 倍、10 % 以上下がったのは {np.mean(r < 0.9):.0%}\n"
                       f"両端とも東側：真ん中で {np.median(r[grp == 2]):.2f} 倍、10 % 以上下がったのは {np.mean(r[grp == 2] < 0.9):.0%}",
            fontsize=10, va="top", color="#333333", linespacing=1.5)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title("(b) リンクごとの T（点 1 つ＝リンク 1 本）", fontsize=12.5, loc="left")
    fig.text(0.05, 0.975, "なぜ授業日の夜 19:00〜20:30 を T に使わないか：研究室などに人が残っていて、土日の昼より よく揺れる",
             fontsize=15, va="top")
    fig.text(0.05, 0.925, "東側＝研究室の近くのノード（北東の廊下 4・10・14、東端 3・12・23、東の階段・EV 前 7・22・24）。"
                          "夜を混ぜると T が上がり、人の動きを見逃す。", fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_c0_evening")


# ------------------------------------------------------------------ 1: T night vs day
def fig_T(JJ):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    Td, Tn = JJ["day"]["T"].astype(float), JJ["night"]["T"].astype(float)
    grp = J7.link_groups(JJ["day"]["links"])
    fig = plt.figure(figsize=(15, 6.4))
    ax = fig.add_axes([0.06, 0.13, 0.4, 0.7])
    for g in (0, 1, 2):
        ax.scatter(Td[grp == g], Tn[grp == g], s=20, color=GCOL[g], alpha=0.8, lw=0, label=GNAME[g])
    lim = [0.28, 5]
    ax.plot(lim, lim, color="#555555", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    tk = [0.3, 0.5, 1, 2, 4]
    for a in (ax.xaxis, ax.yaxis):
        a.set_ticks(tk); a.set_ticklabels([f"{x:g}" for x in tk])
    ax.minorticks_off()
    ax.set_xlabel("T：土日の昼から（dB）", fontsize=11); ax.set_ylabel("T：土日の夜から（dB）", fontsize=11)
    ax.legend(fontsize=10, frameon=False, loc="upper left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) リンクごとの T（線より下＝夜の方が低い）", fontsize=12.5, loc="left")
    bx = fig.add_axes([0.55, 0.13, 0.42, 0.7])
    r = Tn / Td
    bins = np.logspace(np.log2(0.3), np.log2(2.2), 40, base=2)
    bx.hist([r[grp == 2], r[grp == 1], r[grp == 0]], bins=bins, stacked=True, color=[GCOL[2], GCOL[1], GCOL[0]],
            label=[GNAME[2], GNAME[1], GNAME[0]])
    bx.set_xscale("log", base=2)
    xt = [0.3, 0.5, 0.7, 1, 1.5, 2]
    bx.set_xticks(xt); bx.set_xticklabels([f"{x:g}" for x in xt]); bx.minorticks_off()
    bx.axvline(1, color="#555555", lw=1)
    bx.axvline(np.median(r), color="#111111", lw=1.2, ls="--")
    bx.text(np.median(r) * 0.97, bx.get_ylim()[1] * 0.95, f"真ん中 {np.median(r):.2f} 倍", ha="right", va="top", fontsize=11)
    bx.set_xlabel("T（夜） ÷ T（昼）", fontsize=11); bx.set_ylabel("リンクの数", fontsize=11)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.set_title(f"(b) 夜の T は昼の何倍か：{np.mean(r < 1):.0%} のリンクで夜の方が低い", fontsize=12.5, loc="left")
    fig.text(0.06, 0.975, "対照実験：T を土日の夜（19:00〜翌 6:00）だけでつくると、T は低くなる", fontsize=15, va="top")
    fig.text(0.06, 0.925, "同じ土日で人がほとんどいない時間どうしでも、夜は昼より揺れが小さい（昼は少し人が来る・建物の設備が動く などの違いがある）。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_c1_T")


# ------------------------------------------------------------------ 2: through the day
def fig_profile(JJ):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.08, hspace=0.25)
    edges = np.arange(0, 24 * 3600 + 1, 1800)
    for ax, days, title in ((axes[0], J4.CLS, "(a) 授業日 11/23〜27 の平均"), (axes[1], J4.WE, "(b) 土日 11/21・22 の平均")):
        if days is J4.CLS:
            for a, b in P.PERIODS:
                ax.axvspan(hm(a) / 3600, hm(b) / 3600, color="#e6eef8", lw=0, zorder=0)
        for k in ("t34", "day", "night"):
            J = JJ[k]
            dd = np.isin(J["d"], days)
            y = [share(J["lab"], dd & (J["sec"] >= a) & (J["sec"] < b)) for a, b in zip(edges[:-1], edges[1:])]
            ax.plot((edges[:-1] + 900) / 3600, np.array(y) * 100, color=RCOL[k], lw=2 if k == "day" else 1.5,
                    label=RNAME[k])
        ax.set_ylabel("反応ありの割合（%）", fontsize=11)
        ax.set_title(title, fontsize=12.5, loc="left")
        ax.grid(alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=10.5, frameon=False, loc="upper left")
    axes[1].set_xlim(0, 24); axes[1].set_xticks(range(0, 25, 2)); axes[1].set_xticklabels([f"{h}時" for h in range(0, 25, 2)])
    axes[1].set_xlabel("窓の始まりの時刻（30 分ごと）", fontsize=10.5)
    fig.text(0.07, 0.975, "T のつくり方を変えたときの 1 日の流れ（全リンク 165 本）：形は同じで、高さが変わる", fontsize=15, va="top")
    fig.text(0.07, 0.935, "T を低くするほど（灰 → 青 → 緑）、どの時間も反応ありが増える。授業・休み時間の山の位置は 3 つとも同じ。"
                          "土日の昼・土日の夜は、それぞれの T をつくった時間なので、もう片方の日（夜）の T で判定している。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_c2_profile")
    # numbers: correlation of the half-hour profiles
    for days, nm in ((J4.CLS, "class days"), (J4.WE, "weekend days")):
        prof = {}
        for k in ("t34", "day", "night"):
            J = JJ[k]
            dd = np.isin(J["d"], days)
            prof[k] = np.array([share(J["lab"], dd & (J["sec"] >= a) & (J["sec"] < b)) for a, b in zip(edges[:-1], edges[1:])])
        note(f"[profile] {nm}: correlation of the half-hour curves day-night {np.corrcoef(prof['day'], prof['night'])[0, 1]:.3f}, "
             f"day-t34 {np.corrcoef(prof['day'], prof['t34'])[0, 1]:.3f}; mean share t34 {prof['t34'].mean():.2%}, "
             f"day {prof['day'].mean():.2%}, night {prof['night'].mean():.2%}")


# ------------------------------------------------------------------ 3: maps
BANDS4 = [("授業中（1〜4限）", P.PERIODS[:4], H.CLS), ("休み時間（10:40・15:00・16:50）", "breaks", H.CLS),
          ("夜（20:30〜24:00）", [("20:30", "23:59")], H.CLS), ("土日の昼（9:00〜18:40）", [("09:00", "18:40")], H.WE)]


def spearman(a, b):
    from scipy.stats import spearmanr
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).correlation)


def fig_bands(JJ, G, W):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    fig = plt.figure(figsize=(17, 10.4))
    im = None
    note("[maps] heat per cell, T from weekend daytime (day) against T from weekend nights (night)")
    for r, k in enumerate(("day", "night")):
        J = JJ[k]
        for c, (name, spans, days) in enumerate(BANDS4):
            h, tot = P.heat_of(J, W, P.mask_of(J, spans, days))
            lab = "T＝土日の昼" if k == "day" else "T＝土日の夜"
            ims = P.stack(fig, 0.01 + c * 0.247, 0.5 - r * 0.455, 0.235, 0.40, G, h, title=f"{name}　［{lab}］\n全体 {tot:.1f} %")
            im = ims[0]
            if k == "day":
                JJ.setdefault("_h", {})[name] = h
            else:
                hd = JJ["_h"][name]
                top_d = [p for p, _ in P.top_places(G, hd)]
                top_n = [p for p, _ in P.top_places(G, h)]
                note(f"  {name}: all links day {share(JJ['day']['lab'], P.mask_of(JJ['day'], spans, days)):.1%}, "
                     f"night {tot / 100:.1%}; cells day median {np.nanmedian(hd):.1%}, night median {np.nanmedian(h):.1%}; "
                     f"Spearman over cells {spearman(hd, h):.3f}; top-5 places in common {len(set(top_d) & set(top_n))}")
                note(f"    top day: " + ", ".join(f"{p} {v:.0%}" for p, v in P.top_places(G, hd)))
                note(f"    top night: " + ", ".join(f"{p} {v:.0%}" for p, v in P.top_places(G, h)))
    fig.add_artist(plt.Line2D([0.01, 0.99], [0.492, 0.492], color="#bbbbbb", lw=0.8))
    fig.text(0.99, 0.497, "↑ 上の段：T を土日の昼でつくった（今回の方法）", fontsize=11, color="#257de0", ha="right", va="bottom")
    fig.text(0.99, 0.487, "↓ 下の段：T を土日の夜でつくった（対照実験）", fontsize=11, color="#2f9e6e", ha="right", va="top")
    P.colorbar(fig, im, [0.30, 0.035, 0.3, 0.014])
    H.key(fig, 0.64, 0.036, fs=9.5)
    fig.text(0.01, 0.995, "対照実験：T を土日の昼でつくった場合（上）と、土日の夜でつくった場合（下）の地図（授業日は 11/23〜27 の平均）",
             fontsize=15, va="top")
    fig.text(0.01, 0.97, "夜の T の方が低いので、下の段は全体に色が濃い。濃い場所の並び（教室 5251・5351・5451 の列と中央の廊下）は同じ。"
                         "青＝2 % 以下、灰色＝通るリンクが 3 本未満。", fontsize=9.5, va="top", color="#555555")
    save(fig, "fig_c3_bands")


def main():
    JJ = load_all()
    LINES.clear()
    J0, G, W = H.setup()
    assert list(J0["links"]) == list(JJ["day"]["links"])
    fig_evening(JJ)
    fig_T(JJ)
    fig_profile(JJ)
    fig_bands(JJ, G, W)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
