# -*- coding: utf-8 -*-
"""
Task 27: where and when the short-window judgement reacts, over the whole day, with every link (same floor and between floors).
RSSI sheet only. Judgement = t26 (window 17 samples about 10 min, shift 36 s, stamped at the FIRST sample, SD indicator,
T = 99th percentile of the no-class windows, reaction above 1.1 T; weekend judged with that day left out of T).

Figures
  fig_short_timeline  : one row per day (11/21-27), 0-24 h; share of links reacting, by window start time (5-min means),
                        links on the same floor and links between floors.
  fig_short_links3d   : the building with every link whose reaction share in a time band is 10 % or more
                        (class days 11/23-27; one panel for weekend daytime).
  fig_doc_links_3d_all: the earlier 80-min figure for 11/24 (t24, fig_doc_links_3d) redrawn with the links between floors too.
Numbers: t27_timeline_numbers.txt
Run: python t27_timeline_links.py
"""
import os
import numpy as np
import pandas as pd

import t26_short_windows as S
from mlfeat import covered, TT_PERIODS, TT_CORE
from common import HERE

OUT = os.path.join(HERE, "t27_timeline_numbers.txt")
LINES = []
L = 17
KEY = (L, "sd", 99)


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def sec_of(s):
    return int(s[:2]) * 3600 + int(s[3:]) * 60


BANDS = [("1限前", "08:00", "09:00"), ("1限", "09:00", "10:40"), ("2限", "10:50", "12:30"), ("昼休み", "12:30", "13:20"),
         ("3限", "13:20", "15:00"), ("4限", "15:10", "16:50"), ("5限", "17:00", "18:40"), ("5限後", "18:40", "19:00")]
EXTRA = [("深夜", "00:00", "06:00"), ("早朝", "06:00", "08:00"), ("夜（T に使用）", "19:00", "20:30"), ("夜", "20:30", "23:59")]
BREAKS = [("15:00", "15:10"), ("16:50", "17:00")]     # the 10-min breaks a whole 10-min window fits in


def floors(links):
    from t14_locations import NODE_INFO
    return np.array([[NODE_INFO[int(x)][0] for x in Lk.split("-")] for Lk in links])


def band_mask(lo, hi, d, days, a, b):
    return np.isin(d, days) & (lo >= sec_of(a)) & (hi < sec_of(b))


def pair_shares(lab, links, w):
    """share of windows reacting per undirected pair (mean of the two directions) inside mask w"""
    q = lab[w]
    per = {Lk: np.nanmean(q[:, i] == 2) if np.isfinite(q[:, i]).any() else np.nan for i, Lk in enumerate(links)}
    out = {}
    for Lk, v in per.items():
        u, x = map(int, Lk.split("-"))
        out.setdefault(tuple(sorted((u, x))), []).append(v)
    return {k: np.nanmean(v) if np.isfinite(v).any() else np.nan for k, v in out.items()}


def numbers(lab, links, d, sec):
    lo, hi = covered(sec, L)
    fl = floors(links); same = fl[:, 0] == fl[:, 1]
    note(f"links {len(links)}: same floor {same.sum()}, between floors {(~same).sum()}")
    note("reaction share (%), windows lying wholly inside the band; class days 11/23-27 | weekend 11/21-22")
    note(f"{'band':<14}{'all':>7}{'same':>7}{'between':>9} | {'all':>6}{'same':>7}{'between':>9}")
    for name, a, b in EXTRA[:2] + BANDS + EXTRA[2:]:
        row = []
        for days in (S.CLS, S.WE):
            q = lab[band_mask(lo, hi, d, days, a, b)]
            row += [np.nanmean(q == 2) * 100, np.nanmean(q[:, same] == 2) * 100, np.nanmean(q[:, ~same] == 2) * 100]
        note(f"{name + f' {a}-{b}':<20}" + "".join(f"{v:7.1f}" for v in row[:3]) + " | " + "".join(f"{v:7.1f}" for v in row[3:]))
    w = np.zeros(len(d), bool)
    for a, b in BREAKS:
        w |= band_mask(lo, hi, d, S.CLS, a, b)
    wk = np.zeros(len(d), bool)
    for a, b in BREAKS:
        wk |= band_mask(lo, hi, d, S.WE, a, b)
    note(f"same clock times on the weekend: all {np.nanmean(lab[wk] == 2) * 100:.1f}")
    q = lab[w]
    note(f"breaks 15:00 and 16:50 (class days): all {np.nanmean(q == 2) * 100:.1f}, same {np.nanmean(q[:, same] == 2) * 100:.1f}, "
         f"between {np.nanmean(q[:, ~same] == 2) * 100:.1f}")


def fig_timeline(t, lab, links, d, sec):
    import matplotlib.pyplot as plt
    from common import save, INK, INK2, GRID, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    fl = floors(links); same = fl[:, 0] == fl[:, 1]
    days = S.WE + S.CLS
    names = {"2026-11-21": "11/21（土）", "2026-11-22": "11/22（日）", "2026-11-23": "11/23（月・祝、授業あり）",
             "2026-11-24": "11/24（火）", "2026-11-25": "11/25（水）", "2026-11-26": "11/26（木）", "2026-11-27": "11/27（金）"}
    fig = plt.figure(figsize=(15, 12.6))
    top = 0.885; h = (top - 0.06) / len(days)
    hx = fig.add_axes([0.07, top + 0.005, 0.91, 0.045]); hx.axis("off"); hx.set_xlim(0, 24); hx.set_ylim(0, 1)
    marks = [("深夜", 0, 6), ("早朝", 6, 8), ("1限前", 8, 9)] + \
            [(f"{i + 1}限", S.D.hm(a), S.D.hm(b)) for i, (a, b) in enumerate(TT_PERIODS)] + \
            [("昼", 12.5, 13 + 20 / 60), ("5限後", 18 + 40 / 60, 19), ("夜（T）", 19, 20.5), ("夜", 20.5, 24)]
    for name, a, b in marks:
        hx.plot([a + 0.03, b - 0.03], [0.25, 0.25], color=INK2, lw=1)
        for x in (a + 0.03, b - 0.03):
            hx.plot([x, x], [0.15, 0.35], color=INK2, lw=1)
        hx.text((a + b) / 2, 0.45, name, ha="center", va="bottom", fontsize=9 if b - a > 0.9 else 8, color=INK)
    for k, day in enumerate(days):
        ax = fig.add_axes([0.07, top - (k + 1) * h + 0.012, 0.91, h - 0.018])
        dm = d == day
        hr = sec[dm] / 3600
        bins = np.floor(hr * 12) / 12
        for sel, col, lab_ in ((same, INK, f"同じ階のリンク（{same.sum()} 本）"), (~same, C2, f"階をまたぐリンク（{(~same).sum()} 本）")):
            r = np.nanmean(np.where(np.isfinite(lab[dm][:, sel]), lab[dm][:, sel] == 2, np.nan), axis=1) * 100
            s = pd.Series(r).groupby(bins).mean()
            ax.plot(s.index + 1 / 24, s.values, color=col, lw=1.3, label=lab_)
        if day in S.CLS:
            for a, b in TT_PERIODS:
                ax.axvspan(S.D.hm(a), S.D.hm(b), color="#fff1e3", lw=0, zorder=0)
            ax.axvspan(19, 20.5, facecolor="none", edgecolor="#bdbdbd", hatch="///", lw=0, zorder=0)
        else:
            ax.axvspan(9, S.D.hm("18:40"), facecolor="none", edgecolor="#dcdcdc", hatch="///", lw=0, zorder=0)
        ax.set_xlim(0, 24); ax.set_ylim(0, 45)
        ax.set_xticks(range(0, 25, 2)); ax.set_xticks(range(0, 25), minor=True)
        ax.set_yticks([0, 20, 40])
        ax.grid(axis="y", color=GRID, lw=0.6); ax.grid(axis="x", which="major", color=GRID, lw=0.4)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(labelsize=8.5, labelbottom=(k == len(days) - 1))
        ax.text(0.15, 41, names[day], fontsize=10, va="top", color=INK)
        if k == 0:
            ax.legend(loc="upper right", fontsize=9, frameon=False, ncol=2, bbox_to_anchor=(1.0, 1.08))
        if k == 3:
            ax.set_ylabel("反応ありのリンクの割合（%）", fontsize=10)
    fig.axes[-1].set_xlabel("時刻（窓の最初の時刻、5 分ごとの平均）", fontsize=10)
    fig.text(0.01, 0.995, "1 日の流れで見た反応（10 分の窓の揺れ、全 165 本）", fontsize=14, va="top")
    fig.text(0.01, 0.968, "薄いオレンジ＝授業（1〜5 限）　斜線＝T を決めるのに使った時間（平日の夜 19:00〜20:30、土日の昼。土日はその日を外した T で判定）",
             fontsize=9.5, va="top", color=INK2)
    save(fig, "fig_short_timeline")


LEVELS = [(0.40, None, 3.2, "40 % 以上"), (0.20, "#f7a774", 2.1, "20〜40 %"), (0.10, "#fbd3b5", 1.3, "10〜20 %")]


def draw_pairs(ax, E, sh, C2):
    n = {"same": 0, "between": 0}
    from t14_locations import NODE_INFO
    for (u, v), s in sorted(sh.items(), key=lambda kv: np.nan_to_num(kv[1])):
        if not np.isfinite(s) or s < LEVELS[-1][0]:
            continue
        for lv, col, lw, _ in LEVELS:
            if s >= lv:
                E.link(ax, u, v, color=col or C2, lw=lw, zorder=6 + s, solid_capstyle="round")
                break
        n["same" if NODE_INFO[u][0] == NODE_INFO[v][0] else "between"] += 1
    return n


def fig_links3d(t, lab, links, d, sec):
    import matplotlib.pyplot as plt
    import t17_explain3d as E
    from common import save, INK, INK2, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    lo, hi = covered(sec, L)
    panels = [(f"{n}（{a}〜{b}）", band_mask(lo, hi, d, S.CLS, a, b)) for n, a, b in BANDS]
    w = np.zeros(len(d), bool)
    for a, b in BREAKS:
        w |= band_mask(lo, hi, d, S.CLS, a, b)
    panels.append(("休み時間（15:00・16:50 の 10 分）", w))
    panels.append(("土日の昼（9:00〜18:40）", band_mask(lo, hi, d, S.WE, "09:00", "18:40")))
    fig = plt.figure(figsize=(16, 7.4))
    W, Hh = 1 / 5, 0.40
    note("pairs drawn (share >= 10 %): band, same floor, between floors, mean share of all links")
    for i, (title, m) in enumerate(panels):
        r, c = divmod(i, 5)
        ax = fig.add_axes([c * W, 0.47 - r * 0.45, W, Hh])
        E.building(ax, label_rooms=False, floor_labels="left" if c == 0 else None)
        sh = pair_shares(lab, links, m)
        n = draw_pairs(ax, E, sh, C2)
        for f in (2, 3, 4):
            E.draw_nodes(ax, f, s=55, fs=5.5)
        E.limits(ax, left=60 if c == 0 else 10, right=10)
        ax.set_anchor("N")
        tot = np.nanmean(lab[m] == 2) * 100
        ax.set_title(f"{title}　全体 {tot:.1f} %\n10 % 以上 {n['same'] + n['between']} 組（同じ階 {n['same']}・階をまたぐ {n['between']}）",
                     fontsize=9.5, loc="left")
        note(f"  {title}: same {n['same']}, between {n['between']}, all-link share {tot:.1f} %")
    import matplotlib.lines as mlines
    hs = [mlines.Line2D([], [], color=col or C2, lw=lw, label=lab_) for _, col, lw, lab_ in LEVELS]
    fig.legend(handles=hs, loc="lower right", fontsize=9.5, frameon=False, ncol=3, title="その時間帯の窓のうち反応ありの割合（2 方向の平均）",
               title_fontsize=9.5, bbox_to_anchor=(0.99, 0.0))
    fig.text(0.01, 0.995, "どのノードの間が、いつ反応したか（10 分の窓の揺れ、11/23〜27 の平均。右下だけ土日）", fontsize=13.5, va="top")
    save(fig, "fig_short_links3d")


def fig_links3d_80min():
    """t24 fig_doc_links_3d (11/24, 80-min core, variant max_ev_we) with the links between floors as well"""
    import matplotlib.pyplot as plt
    import t17_explain3d as E
    from t14_locations import NODE_INFO
    from common import save, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    R = pd.read_csv(os.path.join(HERE, "t24_links_periods.csv"))
    U = pd.read_csv(os.path.join(HERE, "t24_links_summary.csv"))
    U = U[U.usable]
    day = "2026-11-24"
    fig = plt.figure(figsize=(16, 4.1))
    W = 1 / 5
    note("[80-min, 11/24] pairs with a reaction: period, same floor, between floors")
    for i, (a, b) in enumerate(TT_CORE):
        p = i + 1
        ax = fig.add_axes([i * W, 0.0, W, 0.84])
        E.building(ax, label_rooms=False, floor_labels="left" if i == 0 else None)
        q = R[(R.day == day) & (R.period == p) & R.link.isin(U.link)].set_index("link")["label_max_ev_we"]
        pairs = {}
        for Lk, lab in q.items():
            u, v = map(int, Lk.split("-"))
            pairs.setdefault(tuple(sorted((u, v))), []).append(lab)
        n = {"same": 0, "between": 0}
        for (u, v), labs in pairs.items():
            nr = labs.count("reaction")
            if nr == 0:
                continue
            strong = nr == 2 or len(labs) == 1
            E.link(ax, u, v, color=C2 if strong else "#f7a774", lw=3.0 if strong else 1.8, zorder=6, solid_capstyle="round")
            n["same" if NODE_INFO[u][0] == NODE_INFO[v][0] else "between"] += 1
        for f in (2, 3, 4):
            E.draw_nodes(ax, f, s=55, fs=5.5)
        E.limits(ax, left=60 if i == 0 else 10, right=10)
        ax.set_anchor("N")
        nall = int((q == "reaction").sum())
        ax.set_title(f"{p} 限（{a}〜{b}）反応あり {nall} 本\n組で数えると 同じ階 {n['same']}・階をまたぐ {n['between']}", fontsize=10, loc="left")
        note(f"  period {p}: links {nall}; pairs same {n['same']}, between {n['between']}")
    save(fig, "fig_doc_links_3d_all")


def main():
    t, X, links, d, sec, res = S.run()
    lab = res[KEY]["lab"]
    LINES.clear()
    numbers(lab, links, d, sec)
    fig_timeline(t, lab, links, d, sec)
    fig_links3d(t, lab, links, d, sec)
    fig_links3d_80min()
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
