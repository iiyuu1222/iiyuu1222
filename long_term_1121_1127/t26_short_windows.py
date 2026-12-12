# -*- coding: utf-8 -*-
"""
Task 26: judging every link at SHORT windows all day long (no 80-min periods), with two indicators. RSSI sheet only.

Window: 9 samples (about 5 min) or 17 samples (about 10 min), moved by one sample (36 s), stamped at its FIRST sample
(mlfeat.ALIGN = "start"), at least 5 valid values.
Indicators per link and window:
  sd   : SD floored at 0.3 dB, as a multiple of the link's weekend-daytime (9-18 h) median SD   (shown as x, compared in log2)
  mean : |window mean RSSI - the link's weekend-daytime median of the window means|  in dB   (people block or reflect the wave)
Threshold T per link: from the windows that lie completely inside the no-class times
  (weekday evenings 19:00-20:30 on 11/23-27, weekend daytime 9:00-18:40 on 11/21-22): the highest ("max") or the 99th percentile.
Label: value <= T none, up to 1.1 T unsure, above 1.1 T reaction (for sd: 1.1 times the ratio).
Checks: weekend daytime with one weekend day left out of T; night 0-6 h (never used for T); class periods, lunch, breaks.
The timetable is used only to pick the no-class times for T and to sort the results for reading; the judgement itself
is made at every window.

Outputs: t26_short_numbers.txt, t26_short_profile.csv (share of links reacting per time of day), figures (see figure()).
Run: python t26_short_windows.py
"""
import os
import numpy as np
import pandas as pd

import t24_doc_figs as D                        # sets mlfeat.ALIGN = "start"
import mlfeat
from common import load_rssi, category, HERE
from mlfeat import TT_PERIODS, TT_BREAKS, roll, covered

OUT = os.path.join(HERE, "t26_short_numbers.txt")
LINES = []
WE = ["2026-11-21", "2026-11-22"]
CLS = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
MARGIN = 1.1


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    return D.hm(s) * 3600


def indicators(X, links, L, ref):
    R = roll(X[links], L, 5)
    S = R.std().clip(lower=0.3)
    M = R.mean()
    sd = np.log2(S / S[ref].median())          # compared in log2 so that "1.1 T" is a ratio
    mean = (M - M[ref].median()).abs()
    return {"sd": sd.values, "mean": mean.values}


def masks(d, sec, L):
    lo, hi = covered(sec, L)
    inside = lambda a, b: (lo >= a) & (hi < b)
    m = {}
    m["evening"] = np.isin(d, CLS) & inside(19 * 3600, 20.5 * 3600)
    for day in WE:
        m["we_" + day] = (d == day) & inside(9 * 3600, hm("18:40"))
    m["class"] = np.isin(d, CLS) & np.any([inside(hm(a), hm(b)) for a, b in TT_PERIODS], axis=0)
    m["lunch"] = np.isin(d, CLS) & inside(hm("12:30"), hm("13:20"))
    m["break"] = np.isin(d, CLS) & np.any([inside(hm(a), hm(b)) for a, b in TT_BREAKS if a != "12:30"], axis=0)
    m["night"] = inside(0, 6 * 3600)
    m["early"] = np.isin(d, CLS) & inside(6 * 3600, 8 * 3600)
    return m


def thresholds(V, m, stat):
    f = (lambda A: np.nanmax(A, axis=0)) if stat == "max" else (lambda A: np.nanpercentile(A, stat, axis=0))
    ev, w1, w2 = V[m["evening"]], V[m["we_" + WE[0]]], V[m["we_" + WE[1]]]
    T = f(np.vstack([ev, w1, w2]))
    Tl = {WE[0]: f(np.vstack([ev, w2])), WE[1]: f(np.vstack([ev, w1]))}
    return T, Tl


def label(v, T, kind):
    up = T + np.log2(MARGIN) if kind == "sd" else T * MARGIN
    out = np.where(v <= T, 0, np.where(v <= up, 1, 2)).astype(float)
    out[~np.isfinite(v) | ~np.isfinite(T)[None, :].repeat(len(v), 0)] = np.nan
    return out


def run():
    t, X = load_rssi()
    Ssum = pd.read_csv(os.path.join(HERE, "t24_links_summary.csv"))
    links = list(Ssum.link[Ssum.usable])
    tt = pd.DatetimeIndex(t)
    d = np.asarray(tt.strftime("%Y-%m-%d")); sec = np.asarray(tt.hour * 3600 + tt.minute * 60 + tt.second)
    ref = category(tt) == "weekend_day"
    res = {}
    for L in (9, 17):
        m = masks(d, sec, L)
        Ind = indicators(X, links, L, ref)
        note(f"[window {L} samples = {L * 36 / 60:.1f} min] reference windows: evening {m['evening'].sum()}, "
             f"weekend {m['we_' + WE[0]].sum() + m['we_' + WE[1]].sum()}; links {len(links)}")
        for kind, V in Ind.items():
            for stat in ("max", 99):
                T, Tl = thresholds(V, m, stat)
                lab = label(V, T, kind)
                for day in WE:                      # weekend: one day left out
                    mm = d == day
                    lab[mm] = label(V[mm], Tl[day], kind)
                share = {}
                for cat in ("class", "lunch", "break", "early", "night"):
                    q = lab[m[cat]]
                    share[cat] = np.nanmean(q == 2) if np.isfinite(q).any() else np.nan
                q = lab[m["we_" + WE[0]] | m["we_" + WE[1]]]
                share["weekend"] = np.nanmean(q == 2)
                Tx = 2 ** T if kind == "sd" else T
                note(f"  {kind:>4} T={stat!s:>3}: median T {np.nanmedian(Tx):.2f}{'x' if kind == 'sd' else ' dB'}; reaction share  "
                     + ", ".join(f"{k} {v:.1%}" for k, v in share.items()))
                res[(L, kind, stat)] = dict(lab=lab, T=T, share=share)
    return t, X, links, d, sec, res


LABCOL = ["#e6e6e6", "#f9c9a8", None]


def figure(t, X, links, d, sec, res):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from common import save, INK, INK2, GRID, C1, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    LABCOL[2] = C2
    tt = pd.DatetimeIndex(t)
    L = 17
    key_sd, key_mn = (L, "sd", 99), (L, "mean", 99)
    WD = ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]

    def shade(ax, base, weekday=True):
        at = lambda h: base + pd.Timedelta(hours=h)
        if weekday:
            for a, b in TT_PERIODS:
                ax.axvspan(at(D.hm(a)), at(D.hm(b)), color="#fff1e3", lw=0, zorder=0)

    # (1) share of links reacting, by time of day (5-min steps), weekdays vs weekend, sd and mean
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True)
    base = pd.Timestamp("2026-11-24")
    for ax, key, name in zip(axes, (key_sd, key_mn), ("揺れ（標準偏差が土日の昼の何倍か）", "平均のずれ（平均 RSSI が土日の昼から何 dB ずれたか）")):
        lab = res[key]["lab"]
        shade(ax, base)
        for days, col, lw, txt in ((WD, C2, 1.8, "平日 11/24〜27 の平均"), (WE, C1, 1.4, "土日 11/21・22 の平均")):
            mm = np.isin(d, days)
            share = pd.Series(np.nanmean(lab[mm] == 2, axis=1)).groupby(sec[mm] // 300).mean() * 100
            x = [base + pd.Timedelta(seconds=int(k) * 300) for k in share.index]
            ax.step(x, share.values, where="post", color=col, lw=lw, label=txt)
        ax.set_ylabel("反応ありのリンクの割合（%）", fontsize=9.5)
        ax.set_title(name, loc="left", fontsize=11.5)
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_ylim(0, 30)
    axes[0].legend(loc="upper right", fontsize=9.5, frameon=False)
    axes[-1].set_xlim(base, base + pd.Timedelta(hours=24))
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 2)))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.text(0.01, 0.995, "10 分の窓で 1 日中判定したとき、反応ありになったリンクの割合（165 本中）", fontsize=13.5, va="top")
    fig.text(0.01, 0.955, "窓は 17 個（約 10 分）を 36 秒ずつずらし、窓の最初の時刻に表示。T＝そのリンクの授業のない時間の窓の上位 1 %（99 パーセンタイル）。"
             "5 分ごとに平均して表示。薄いオレンジ＝授業の時間（1〜5 限、読みやすさのためだけに表示）。土日は 1 日ずつ外した T で判定。",
             fontsize=8.6, va="top", color=INK2)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.06, hspace=0.22)
    save(fig, "fig_short_profile")

    # (2) example links: values with T on 11/24, and the judgement strips on 11/21 and 11/24
    ex = [("8-9", "8→9"), ("13-9", "13→9"), ("8-11", "8→11")]
    fig = plt.figure(figsize=(13, 9.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.25, 1.5], hspace=0.32)
    day = "2026-11-24"; base = pd.Timestamp(day); mm = d == day
    j = links.index("8-9")
    for r, (key, ylab) in enumerate(((key_sd, "揺れ（土日の昼の何倍か）"), (key_mn, "平均のずれ（dB）"))):
        ax = fig.add_subplot(gs[r])
        lab = res[key]["lab"][:, j]; T = res[key]["T"][j]
        V = indicators(X, ["8-9"], L, category(tt) == "weekend_day")[key[1]][:, 0]
        v = 2 ** V if key[1] == "sd" else V
        Tx, up = (2 ** T, 2 ** T * MARGIN) if key[1] == "sd" else (T, T * MARGIN)
        for a, b in TT_PERIODS:
            for x0 in (D.hm(a), D.hm(b)):
                ax.axvline(base + pd.Timedelta(hours=x0), color="#d9a77a", lw=0.6, ls=(0, (2, 2)), zorder=2)
        ax.plot(tt[mm], v[mm], color=INK, lw=0.7, zorder=3)
        ax.axhline(Tx, color=INK, lw=1.2); ax.axhline(up, color=INK, lw=0.8, ls=(0, (3, 2)))
        rr = mm & (lab == 2)
        ax.fill_between(tt[mm], 0, 1, where=rr[mm], transform=ax.get_xaxis_transform(), color=C2, alpha=0.22, lw=0, zorder=1)
        ax.text(base + pd.Timedelta(hours=23.9), up * 1.05, f"1.1T＝{up:.2f}", ha="right", va="bottom", fontsize=9, color=INK2)
        ax.text(base + pd.Timedelta(hours=23.9), Tx * 0.95, f"T＝{Tx:.2f}", ha="right", va="top", fontsize=9)
        if key[1] == "sd":
            ax.set_yscale("log"); ax.set_yticks([1, 2, 4, 8, 16]); ax.set_yticklabels(["1", "2", "4", "8", "16"]); ax.minorticks_off()
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.set_xlim(base, base + pd.Timedelta(hours=24))
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 25, 2))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_title(f"({'a' if r == 0 else 'b'}) 8→9 の 11/24（火）：{'揺れ' if r == 0 else '平均のずれ'}　オレンジの縦帯＝反応あり、点線＝時限の境目", loc="left", fontsize=11)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    ax = fig.add_subplot(gs[2])
    cmap = ListedColormap(["#ffffff"] + LABCOL); norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5, 2.5], 4)
    rows, names = [], []
    for k, nm in ex:
        jj = links.index(k)
        for dd, dj in ((WE[0], "11/21 土"), ("2026-11-24", "11/24 火")):
            q = res[key_sd]["lab"][d == dd, jj]
            rows.append(np.where(np.isfinite(q), q, -1)); names.append(f"{nm}　{dj}")
    A = np.array(rows)
    ax.imshow(A, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest", extent=(0, 24, len(rows) - 0.5, -0.5))
    for a, b in TT_PERIODS:
        for x0 in (D.hm(a), D.hm(b)):
            ax.axvline(x0, color="#d9a77a", lw=0.6, ls=(0, (2, 2)))
    for y in (1.5, 3.5):
        ax.axhline(y, color=INK, lw=0.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(names, fontsize=9)
    ax.set_xticks(range(0, 25, 2)); ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 2)])
    ax.set_title("(c) 揺れでの判定（窓ごと）　8→9＝廊下→教室 5251、13→9＝教室 5351→教室 5251、8→11＝2 階の廊下→3 階の廊下\n"
                 "オレンジ＝反応あり、薄いオレンジ＝判定できない、灰色＝反応なし、白＝データなし。点線＝時限の境目", loc="left", fontsize=10.5)
    fig.text(0.01, 0.995, "10 分の窓で 1 日中判定した例（T＝授業のない時間の窓の上位 1 %）", fontsize=13.5, va="top")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.04)
    save(fig, "fig_short_examples")


def check_figure(t, X, links, d, sec, res):
    """Does the judgement work? (a) times that should be empty vs busy, (b) around the breaks, (c) every link weekday vs weekend."""
    import matplotlib.pyplot as plt
    from common import save, INK, INK2, GRID, C1, C2
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]
    L = 17
    lab = res[(L, "sd", 99)]["lab"]
    m = masks(d, sec, L)
    lo, hi = covered(sec, L)
    WD = np.isin(d, CLS)
    fig = plt.figure(figsize=(14, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.0], wspace=0.42)
    # (a)
    ax = fig.add_subplot(gs[0])
    cats = [("深夜 0〜6 時（全日）", m["night"], False), ("土日の昼 9〜18:40", m["we_" + WE[0]] | m["we_" + WE[1]], False),
            ("平日の早朝 6〜8 時", m["early"], False), ("平日の授業中", m["class"], True), ("平日の昼休み", m["lunch"], True),
            ("平日の休み時間", m["break"], True)]
    vals = [np.nanmean(lab[mk] == 2) * 100 for _, mk, _ in cats]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, vals, color=[C2 if busy else "#9e9e9e" for _, _, busy in cats], height=0.62)
    for yy, v in zip(y, vals):
        ax.text(v + 0.4, yy, f"{v:.1f} %", va="center", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([c for c, _, _ in cats], fontsize=9.5)
    ax.set_xlim(0, 27); ax.set_xlabel("反応ありの割合（%、165 本 × 窓）", fontsize=9.5)
    ax.axhline(2.5, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(26.5, 4.0, "人がいない\nはずの時間", ha="right", va="center", fontsize=9, color="#6f6f6f")
    ax.text(26.5, 1.0, "人がいる\n平日の昼", ha="right", va="center", fontsize=9, color=C2)
    ax.set_title("(a) 人がいないはずの時間は\nほとんど反応しない", loc="left", fontsize=11.5)
    # (b) around the 10-min breaks (10:40, 15:00, 16:50), by window start time
    ax = fig.add_subplot(gs[1])
    offs = np.arange(-40 * 60, 50 * 60 + 1, 36)
    for days, col, nm in ((CLS, C2, "平日（11/23〜27）"), (WE, C1, "土日の同じ時刻")):
        curve = []
        for o in offs:
            mk = np.isin(d, days) & np.any([(sec - hm(b) >= o) & (sec - hm(b) < o + 36) for b in ("10:40", "15:00", "16:50")], axis=0)
            curve.append(np.nanmean(lab[mk] == 2) * 100 if mk.any() else np.nan)
        ax.plot(offs / 60, curve, color=col, lw=1.8, label=nm)
    ax.axvspan(0, 10, color="#fde0cf", lw=0, zorder=0)
    ax.axvspan(-10, 0, color="#fff4ec", lw=0, zorder=0)
    ax.text(5, 31.5, "休み時間", ha="center", va="top", fontsize=9)
    ax.text(-5, 31.5, "直前\n10 分", ha="center", va="top", fontsize=8, color="#6f6f6f")
    ax.set_xlim(-40, 50); ax.set_ylim(0, 32)
    ax.set_xlabel("休み時間の始まりからの時間（分、窓の最初の時刻）", fontsize=9.5)
    ax.set_ylabel("反応ありのリンクの割合（%）", fontsize=9.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=9, frameon=False)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("(b) 時間割を使っていないのに、\n休み時間（10:40・15:00・16:50）に山ができる", loc="left", fontsize=11.5)
    # (c) every link: weekday daytime vs weekend daytime
    ax = fig.add_subplot(gs[2])
    wd = WD & (lo >= 9 * 3600) & (hi < hm("18:40"))
    we = m["we_" + WE[0]] | m["we_" + WE[1]]
    xs = np.nanmean(lab[we] == 2, axis=0) * 100; ys = np.nanmean(lab[wd] == 2, axis=0) * 100
    room = np.array([any(n in (9, 13, 16) for n in map(int, l.split("-"))) for l in links])
    ax.scatter(xs[~room], ys[~room], s=18, color="#9e9e9e", lw=0, label="それ以外のリンク")
    ax.scatter(xs[room], ys[room], s=22, color=C2, lw=0, label="教室のノード（9・13・16）を含むリンク")
    ax.plot([0, 12], [0, 12], color=INK, lw=0.8, ls=(0, (3, 2)))
    above = int((ys > xs).sum()); same = int((ys == xs).sum())
    ax.text(11.8, 13.5, "点線＝平日と土日が同じ\nこれより上＝平日のほうがよく反応", ha="right", va="bottom", fontsize=8.4, color=INK2)
    ax.set_xlim(-0.5, 12); ax.set_ylim(-1, 66)
    ax.set_xlabel("土日の昼に反応した割合（%）", fontsize=9.5); ax.set_ylabel("平日の昼に反応した割合（%）", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8.3, frameon=False)
    ax.set_title(f"(c) リンクごと：165 本中 {above} 本が\n平日のほうがよく反応する", loc="left", fontsize=11.5)
    for a_ in fig.axes:
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    fig.text(0.01, 0.995, "短い窓（10 分）の揺れによる判定は、人の動きに反応しているか", fontsize=13.5, va="top")
    fig.subplots_adjust(left=0.12, right=0.99, top=0.8, bottom=0.12)
    save(fig, "fig_short_check")
    note(f"[check, 10-min sd, 99th] links reacting more on weekday daytime than weekend daytime: {above} of {len(links)} (equal {same}); "
         f"classroom-node links {room.sum()}: weekday {np.nanmean(lab[wd][:, room] == 2):.1%}, weekend {np.nanmean(lab[we][:, room] == 2):.1%}; "
         f"others weekday {np.nanmean(lab[wd][:, ~room] == 2):.1%}, weekend {np.nanmean(lab[we][:, ~room] == 2):.1%}")
    for nm, mk, _ in cats:
        note(f"  {nm}: {np.nanmean(lab[mk] == 2):.2%}")


def main():
    out = run()
    figure(*out)
    check_figure(*out)
    with open(OUT, "w") as f:
        f.write("\n".join(LINES) + "\n")
    return out


if __name__ == "__main__":
    main()
