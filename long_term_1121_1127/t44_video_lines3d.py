# -*- coding: utf-8 -*-
"""
Task 44: videos and images of WHICH NODE PAIRS react, drawn as straight lines between the nodes in a 3-D (oblique)
view of floors 2-4. No ellipses and no cells: each line joins the two nodes of a link. RSSI sheet only.

Judgement: t37 (four steps, T from weekend daytime 9:00-18:40, windows of 17 samples moved by one sample and stamped at
their FIRST sample). The two directions of a pair (a->b and b->a) are put together: the value of a line in a frame is
  (windows judged "reaction") / (windows with data)
over the windows idx-half .. idx+half of both directions (the same smoothing as the map videos of t32).
Drawing: thicker and darker = more "reaction"; thin blue = no reaction (2 % or less, as the maps); thin grey = no data
in that frame. Nodes in the same place on different floors stand one above the other, so a line between floors is
vertical or slanting. A line that would run straight through a third node in the drawing (e.g. 2F -> 4F in the same
place, through the 3F node) is drawn slightly bowed so that it can be told apart; the bowed pairs are listed in the
numbers file.

Also: which pairs can communicate at all (from the RSSI sheet: a directed link with no column = never received in the
week; links with data on too few windows are left out of the judgement, t23/t24 "usable").

Output (folder video/ for the videos and the still):
  video/v4_lines_1124.mp4      11/24 (Tue) 7:00-21:00, one frame per 2 windows (72 s), smoothed over 5 windows, 20 fps
  video/v5_lines_week.mp4      the whole week, one frame per 10 windows (6 min), smoothed over 11 windows, 24 fps
  video/still_lines_1124_1038.png   the frame of 11/24 10:38 (break)
  fig_lines3d_moments.png/pdf  six moments of 11/24 in the same drawing
  fig_lines3d_comm.png/pdf     which pairs are used, which communicate only a little, which never communicate
  t44_lines_numbers.txt
Run: python t44_video_lines3d.py [v4 v5 figs]
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

import t29_map as M
import t30_heat as H
import t32_video as V
from common import HERE, load_rssi, save

M.HZ = 205.0                     # a little more room between the floors than the plan figures (165)
OUT = os.path.join(HERE, "t44_lines_numbers.txt")
LINES = []
VMAX = 0.4
BASE_COL, BASE_LW = "#c9ced6", 0.7
QUIET_LW = 0.8
SHORT = {"W": "西の階段前", "CL": "教室 5{f}51", "C": "中央の廊下", "EV": "東の階段前", "NE": "北東の廊下", "E": "東端"}
INK, QUIET_INK = "#1f2937", "#4b5563"


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def name(n):
    d = M.NODES[n]
    return f"{d['floor']}F " + SHORT[d["place"]].format(f=d["floor"])


# ------------------------------------------------------------------ pairs and their drawing paths
def pairs_of(J):
    links = [str(x) for x in J["links"]]
    P = {}
    for j, lk in enumerate(links):
        a, b = map(int, lk.split("-"))
        P.setdefault(tuple(sorted((a, b))), []).append(j)
    keys = sorted(P)
    return keys, [P[k] for k in keys]


def path(a, b, n=24):
    """projected points of the line a-b; bowed when a third node lies on it in the drawing"""
    pa = np.array(M.proj(M.NODES[a]["x"], M.NODES[a]["y"], M.NODES[a]["floor"]), float)
    pb = np.array(M.proj(M.NODES[b]["x"], M.NODES[b]["y"], M.NODES[b]["floor"]), float)
    d = pb - pa
    L = np.linalg.norm(d)
    u = d / L
    nrm = np.array([-u[1], u[0]])
    if nrm[0] < 0:
        nrm = -nrm
    hit = []
    for c, dc in M.NODES.items():
        if c in (a, b):
            continue
        pc = np.array(M.proj(dc["x"], dc["y"], dc["floor"]), float)
        t = np.dot(pc - pa, u) / L
        if 0.03 < t < 0.97 and abs(np.dot(pc - pa, nrm)) < 12:
            hit.append(c)
    if not hit:
        return np.array([pa, pb]), hit
    ctrl = (pa + pb) / 2 + nrm * 0.16 * L
    s = np.linspace(0, 1, n)[:, None]
    return (1 - s) ** 2 * pa + 2 * (1 - s) * s * ctrl + s ** 2 * pb, hit


# ------------------------------------------------------------------ values per frame
def pair_rates(J, cols, idx, half):
    """(pairs, frames) share of reaction among the windows with data, NaN where no data"""
    lab = J["lab"]
    n = len(lab)
    R = np.full((len(cols), len(idx)), np.nan)
    for k, i in enumerate(idx):
        q = lab[max(0, i - half):min(n, i + half + 1)]
        ok = (q >= 0)
        re = (q == 2)
        for p, c in enumerate(cols):
            v = ok[:, c].sum()
            if v:
                R[p, k] = re[:, c].sum() / v
    return R


def styles(rates):
    """colours, widths and drawing order for one frame"""
    cm = H.heat_cmap(VMAX)
    col = np.zeros((len(rates), 4))
    lw = np.zeros(len(rates))
    for p, r in enumerate(rates):
        if not np.isfinite(r):
            col[p] = (0, 0, 0, 0); lw[p] = 0
        elif r <= H.QUIET:
            col[p] = H.QUIET_COLOR + (0.45,); lw[p] = QUIET_LW
        else:
            c = np.array(cm(min(r, VMAX) / VMAX))
            c[3] = max(c[3], 0.6)
            col[p] = c; lw[p] = 1.2 + 3.8 * min(r / VMAX, 1.0)
    order = np.argsort(np.nan_to_num(rates, nan=-1.0), kind="stable")
    return col, lw, order


def draw_base(ax, floor_labels=True, names=False):
    """the 3-D building of t29 (muted), with the rooms a little darker so that the three floors read as layers"""
    n0 = len(ax.patches)
    M.draw_3d(ax, names=names, mute=True, nodes=False, floor_labels=floor_labels)
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:                       # rooms and corridors (stairs and EV stay grey)
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")


class LinePanel:
    def __init__(self, ax, paths, node_size=240, node_fs=9.5, floor_labels=True, names=False):
        from matplotlib.collections import LineCollection
        draw_base(ax, floor_labels=floor_labels, names=names)
        self.paths = paths
        ax.add_collection(LineCollection(paths, colors=BASE_COL, linewidths=BASE_LW, zorder=12, capstyle="round"))
        self.lc = LineCollection(paths, zorder=14, capstyle="round")
        ax.add_collection(self.lc)
        M.draw_nodes_3d(ax, size=node_size, fs=node_fs, zorder=30)

    def set(self, rates):
        col, lw, order = styles(rates)
        self.lc.set_segments([self.paths[p] for p in order])
        self.lc.set_color(col[order])
        self.lc.set_linewidth(lw[order])


def legend_lines(fig, x, y, fs=9.5, dy=0.032, dx=0.0):
    import matplotlib.lines as ml
    cm = H.heat_cmap(VMAX)
    items = [(cm(1.0), 1.2 + 3.8, "太く濃い＝「反応あり」が多い（40 % 以上）"), (cm(0.25), 1.2 + 3.8 * 0.25, "細く淡い＝少し反応（10 % ほど）"),
             (H.QUIET_COLOR + (0.45,), QUIET_LW, "青い細線＝反応なし（2 % 以下）"), (BASE_COL, BASE_LW + 0.5, "灰色の細線＝この時間はデータなし")]
    for k, (c, w, t) in enumerate(items):
        xx, yy = x + k * dx, y - k * dy
        fig.lines.append(ml.Line2D([xx, xx + 0.035], [yy, yy], transform=fig.transFigure, color=c, lw=w, solid_capstyle="round"))
        fig.text(xx + 0.043, yy, t, fontsize=fs, va="center", color="#333333")


def top_pairs(keys, rates, n=3):
    ok = np.isfinite(rates)
    o = sorted([p for p in np.where(ok)[0] if rates[p] > H.QUIET], key=lambda p: -rates[p])
    return [(keys[p], rates[p]) for p in o[:n]], int(np.sum(ok & (rates >= 0.4)))


# ------------------------------------------------------------------ videos
def frame_fig(keys, paths, title, sub):
    import matplotlib.pyplot as plt
    M._font()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=125)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 0.6, 0.9])
    lp = LinePanel(ax, paths)
    fig.text(0.012, 0.985, title, fontsize=15, va="top")
    fig.text(0.012, 0.945, sub, fontsize=8.8, va="top", color="#555555")
    x = 0.615
    T = {"day": fig.text(x, 0.93, "", fontsize=17, va="top", color="#222222"),
         "clock": fig.text(x, 0.885, "", fontsize=44, va="top", color="#111111"),
         "span": fig.text(x, 0.775, "", fontsize=11, va="top", color="#555555"),
         "seg": fig.text(x, 0.735, "", fontsize=19, va="top"),
         "head": fig.text(x, 0.66, "反応が多い組（% はこの 10 分で「反応あり」の窓の割合）", fontsize=11, va="top", color="#555555"),
         "top": [fig.text(x, 0.625 - 0.036 * k, "", fontsize=12, va="top", color="#222222") for k in range(3)],
         "n40": fig.text(x, 0.515, "", fontsize=10.5, va="top", color="#555555")}
    legend_lines(fig, x, 0.455, fs=9.2, dy=0.03)
    return fig, lp, T


def set_texts(T, keys, day, s, rates, span):
    T["day"].set_text(V.DAYNAME[day])
    T["clock"].set_text(V.clock(s))
    T["span"].set_text(span)
    lab, col = V.timetable_label(day, s)
    T["seg"].set_text(lab); T["seg"].set_color(col)
    tp, n40 = top_pairs(keys, rates)
    for k in range(3):
        if k < len(tp):
            (a, b), r = tp[k]
            T["top"][k].set_text(f"{k + 1}. {a}–{b}　{name(a)} ↔ {name(b)}　{r:.0%}")
        else:
            T["top"][k].set_text("目立った反応なし" if k == 0 else "")
    T["n40"].set_text(f"40 % 以上の組：{n40} 組（線のある 91 組のうち）")


def curve_axes(fig, rect):
    cx = fig.add_axes(rect)
    for sp in ("top", "right"):
        cx.spines[sp].set_visible(False)
    cx.tick_params(labelsize=8.5)
    return cx


def video_day(J, keys, cols, paths, day="2026-11-24", tag="1124", t0="07:00", t1="21:00", step=2, half=2, fps=20):
    import matplotlib.pyplot as plt
    sel = np.where((J["d"] == day) & (J["sec"] >= V.hm(t0)) & (J["sec"] < V.hm(t1)))[0]
    idx = sel[::step]
    R = pair_rates(J, cols, idx, half)
    fig, lp, T = frame_fig(keys, paths, "どのノードの間が反応しているか（5 号館 2〜4 階をななめ上から、RSSI の揺れから判定）",
                           "線＝2 台のノードを結ぶリンク（2 方向をまとめた）。太く濃いほど、この 10 分で「反応あり」の割合が高い。"
                           "同じ場所の上下の階のノードは縦に並ぶ。")
    dm = J["d"] == day
    cs = V.curve(J, dm, half)
    csec = J["sec"][dm]
    cx = curve_axes(fig, [0.63, 0.075, 0.345, 0.2])
    V.shade_periods(cx, lambda d_, s_: s_ / 3600, [day], 1)
    cx.plot(csec / 3600, cs * 100, color="#c2410c", lw=1.2)
    win = (csec >= V.hm(t0)) & (csec < V.hm(t1))
    cx.set_xlim(V.hm(t0) / 3600, V.hm(t1) / 3600); cx.set_ylim(0, max(30, np.nanmax(cs[win]) * 110))
    hrs = range(int(V.hm(t0) / 3600), int(V.hm(t1) / 3600) + 1, 2)
    cx.set_xticks(list(hrs)); cx.set_xticklabels([f"{h}時" for h in hrs], fontsize=8.5)
    cx.set_title("建物全体で「反応あり」の割合（%）　薄茶の帯＝授業の時間", fontsize=9.5, loc="left", color="#333333")
    cur = cx.axvline(0, color="#111111", lw=1.2)
    os.makedirs(V.OUTDIR, exist_ok=True)
    out = os.path.join(V.OUTDIR, f"v4_lines_{tag}.mp4")
    wr = V.Writer(fig, out, fps)
    k_still = int(np.argmin(np.abs(J["sec"][idx] - V.hm("10:38"))))
    for k, i in enumerate(idx):
        lp.set(R[:, k])
        set_texts(T, keys, day, J["sec"][i], R[:, k], f"この絵＝{V.clock(J['sec'][i])} から始まる 10 分間（前後 1 分ほどもならした値）")
        x = J["sec"][i] / 3600
        cur.set_xdata([x, x])
        wr.frame()
        if k == k_still:
            fig.savefig(os.path.join(V.OUTDIR, f"still_lines_{tag}_1038.png"), dpi=125)
            tp, n40 = top_pairs(keys, R[:, k], n=8)
            note(f"[still] {day} {V.clock(J['sec'][i])}: pairs >= 40 % {n40}; top " +
                 ", ".join(f"{a}-{b} {r:.0%}" for (a, b), r in tp))
    wr.close()
    plt.close(fig)
    note(f"[video] {out}: {len(idx)} frames")


def video_week(J, keys, cols, paths, step=10, half=5, fps=24):
    import matplotlib.pyplot as plt
    idx = np.arange(0, len(J["d"]), step)
    R = pair_rates(J, cols, idx, half)
    fig, lp, T = frame_fig(keys, paths, "1 週間を早送り：どのノードの間が反応しているか（11/21〜27）",
                           "線＝2 台のノードを結ぶリンク（2 方向をまとめた）。太く濃いほど「反応あり」の割合が高い。1 コマ＝6 分。")
    days = H.WE + H.CLS
    xd = lambda d_, s_: days.index(d_) + s_ / 86400
    xs = np.array([xd(d, s) for d, s in zip(J["d"], J["sec"])])
    cs = V.curve(J, np.ones(len(J["d"]), bool), half)
    cx = curve_axes(fig, [0.63, 0.075, 0.345, 0.2])
    for k, d in enumerate(days):
        if d in H.WE:
            cx.axvspan(k, k + 1, color="#f1f1f1", lw=0, zorder=0)
    V.shade_periods(cx, xd, days, 1)
    cx.plot(xs, cs * 100, color="#c2410c", lw=0.6)
    cx.set_xlim(0, 7); cx.set_ylim(0, 40)
    cx.set_xticks(np.arange(7) + 0.5); cx.set_xticklabels(["土", "日", "月", "火", "水", "木", "金"], fontsize=9)
    cx.tick_params(axis="x", length=0)
    for k in range(1, 7):
        cx.axvline(k, color="#cccccc", lw=0.6)
    cx.set_title("建物全体で「反応あり」の割合（%）　灰色＝土日、薄茶＝授業の時間", fontsize=9.5, loc="left")
    cur = cx.axvline(0, color="#111111", lw=1.2)
    out = os.path.join(V.OUTDIR, "v5_lines_week.mp4")
    wr = V.Writer(fig, out, fps)
    for k, i in enumerate(idx):
        lp.set(R[:, k])
        set_texts(T, keys, J["d"][i], J["sec"][i], R[:, k], f"この絵＝{V.clock(J['sec'][i])} から始まる 10 分間（前後 3 分ほどもならした値）")
        cur.set_xdata([xs[i]] * 2)
        wr.frame()
    wr.close()
    plt.close(fig)
    note(f"[video] {out}: {len(idx)} frames")


def week_summary(J, cols, step=10, half=5):
    """per day, the frames of the week video: pairs >= 40 % and quiet pairs, in the daytime 9:00-18:40 and at night 0:00-6:00"""
    idx = np.arange(0, len(J["d"]), step)
    R = pair_rates(J, cols, idx, half)
    n40 = (R >= 0.4).sum(0)
    has = np.isfinite(R).sum(0)
    quiet = (R <= 0.02).sum(0)
    d = np.asarray(J["d"])[idx]
    sec = np.asarray(J["sec"])[idx]
    day_ = (sec >= V.hm("09:00")) & (sec < V.hm("18:40"))
    night = sec < V.hm("06:00")
    for dd in H.WE + H.CLS:
        m, mn = (d == dd) & day_, (d == dd) & night
        kind = "weekend" if dd in H.WE else "class day"
        note(f"[week] {dd} ({kind}): daytime 9:00-18:40 frames {m.sum()}: pairs >= 40 % mean {n40[m].mean():.1f} "
             f"(max {n40[m].max()}), quiet share {np.mean(quiet[m] / has[m]):.0%}; night 0:00-6:00 frames {mn.sum()}: "
             f"pairs >= 40 % mean {n40[mn].mean():.1f} (max {n40[mn].max()}), quiet share {np.mean(quiet[mn] / has[mn]):.0%}")


# ------------------------------------------------------------------ images
MOMENTS = [("03:00", "夜中"), ("09:30", "1 限の途中"), ("10:38", "休み時間（10:40〜）"), ("12:45", "昼休み"),
           ("14:00", "3 限の途中"), ("20:00", "夜（研究室に人が残る時間）")]


def fig_moments(J, keys, cols, paths, day="2026-11-24", half=2):
    import matplotlib.pyplot as plt
    M._font()
    sel = np.where(J["d"] == day)[0]
    idx = [int(sel[np.argmin(np.abs(J["sec"][sel] - V.hm(t)))]) for t, _ in MOMENTS]
    R = pair_rates(J, cols, idx, half)
    fig = plt.figure(figsize=(19, 11.2))
    for k, ((t, lab), i) in enumerate(zip(MOMENTS, idx)):
        r, c = divmod(k, 3)
        ax = fig.add_axes([0.005 + c * 0.332, 0.5 - r * 0.455, 0.325, 0.4])
        lp = LinePanel(ax, paths, node_size=120, node_fs=7, floor_labels=(c == 0))
        lp.set(R[:, k])
        tp, n40 = top_pairs(keys, R[:, k])
        ax.set_title(f"11/24（火）{V.clock(J['sec'][i])}〜　{lab}\n40 % 以上の組 {n40}", fontsize=12, loc="left", color=INK)
        note(f"[moments] {V.clock(J['sec'][i])} {lab}: pairs >= 40 % {n40}; with data {int(np.isfinite(R[:, k]).sum())}; "
             f"quiet (<= 2 %) {int(np.sum(R[:, k] <= H.QUIET))}; top " + ", ".join(f"{a}-{b} {v:.0%}" for (a, b), v in tp))
    fig.text(0.01, 0.995, "どのノードの間が反応しているか：11/24（火）の 6 つの時刻（動画 v4 の同じ時刻のコマ）", fontsize=16, va="top")
    fig.text(0.01, 0.968, "線＝2 台のノードを結ぶリンク（2 方向をまとめた）。値＝その時刻から始まる 10 分の窓（前後 2 窓もならす）のうち「反応あり」の割合。"
                          "同じ場所の上下の階のノードは縦に並ぶ。", fontsize=10, va="top", color="#555555")
    legend_lines(fig, 0.02, 0.035, fs=10.5, dy=0.0, dx=0.245)
    save(fig, "fig_lines3d_moments")
    plt.close(fig)


def comm_table():
    t, X = load_rssi()
    av = X.notna().mean()
    S = pd.read_csv(os.path.join(HERE, "t24_links_summary.csv")).set_index("link")
    rows = []
    for a, b in itertools.combinations(sorted(M.NODES), 2):
        cat, avl = [], []
        for s, r in ((a, b), (b, a)):
            k = f"{s}-{r}"
            if k not in av.index:
                cat.append("N"); avl.append(0.0)
            else:
                cat.append("U" if bool(S.usable.get(k, False)) else "W"); avl.append(float(av[k]))
        da, db = M.NODES[a], M.NODES[b]
        dist = np.sqrt((da["x"] - db["x"]) ** 2 + (da["y"] - db["y"]) ** 2) * 0.16
        rows.append(dict(a=a, b=b, ab=cat[0], ba=cat[1], av_ab=avl[0], av_ba=avl[1], dfloor=abs(da["floor"] - db["floor"]),
                         dist_h=dist))
    D = pd.DataFrame(rows)
    c = D.ab + D.ba
    D["group"] = np.where(c.str.contains("U"), "used", np.where(c == "NN", "never", "weak"))
    D["both"] = (D.ab == "U") & (D.ba == "U")
    return D, len(X.columns), int((av > 0).sum())


def fig_comm():
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    M._font()
    D, ncol, _ = comm_table()
    note(f"[comm] directed links in the RSSI sheet {ncol} of {18 * 17}; never received (no column) {18 * 17 - ncol}")
    note(f"[comm] pairs {len(D)}: used {int((D.group == 'used').sum())} (both directions {int(D.both.sum())}, one direction "
         f"{int(((D.group == 'used') & ~D.both).sum())}); a little only {int((D.group == 'weak').sum())}; never "
         f"{int((D.group == 'never').sum())}")
    for g in ("used", "weak", "never"):
        m = D.group == g
        fl = D.dfloor[m].value_counts().sort_index()
        note(f"[comm] {g}: by floors apart " + ", ".join(f"{k}: {v}" for k, v in fl.items()) +
             f"; horizontal distance median {D.dist_h[m].median():.1f} m (min {D.dist_h[m].min():.1f}, max {D.dist_h[m].max():.1f})")
    W_ = D[D.group == "weak"]
    note("[comm] a little only, best direction share of samples received: " +
         ", ".join(f"{r.a}-{r.b} {max(r.av_ab, r.av_ba):.1%}" for r in W_.sort_values(["av_ab", "av_ba"]).itertuples()))
    panels = [("used", "① 地図・動画に使った組", "#257de0"), ("weak", "② 受信はあるが少なく、使っていない組", "#f47230"),
              ("never", "③ 1 週間で 1 回も受信がない組（通信できない）", "#c0392b")]
    wmax = float(np.maximum(W_.av_ab, W_.av_ba).max())
    fig = plt.figure(figsize=(21, 7.2))
    for k, (g, title, col) in enumerate(panels):
        ax = fig.add_axes([0.003 + k * 0.333, 0.1, 0.328, 0.7])
        ax.set_anchor("N")
        draw_base(ax, floor_labels=(k == 0))
        m = D[D.group == g]
        segs, cols, lws, ls = [], [], [], []
        for r in m.itertuples():
            p, _ = path(r.a, r.b)
            segs.append(p)
            if g == "used":
                cols.append(col); lws.append(1.8 if r.both else 1.2); ls.append("solid" if r.both else (0, (3, 2)))
            elif g == "weak":
                cols.append(col); lws.append(1.0 + 3.0 * max(r.av_ab, r.av_ba) / wmax); ls.append("solid")
            else:
                cols.append(col); lws.append(1.6); ls.append((0, (2, 1.5)))
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws, linestyles=ls, zorder=14, capstyle="round"))
        M.draw_nodes_3d(ax, size=150, fs=8, zorder=30)
        n = len(m)
        if g == "used":
            sub = f"{n} 組（実線＝2 方向とも {int(m.both.sum())} 組、点線＝片方向だけ {n - int(m.both.sum())} 組）"
        elif g == "weak":
            sub = f"{n} 組（線が太いほど受信が多い。いちばん多い組でも受信は {wmax:.0%}）"
        else:
            sub = f"{n} 組（どちら向きも RSSI シートに 1 回も値がない）"
        ax.set_title(f"{title}\n{sub}", fontsize=12, loc="left", color=INK)
    tot = len(D)
    fig.text(0.01, 0.99, f"どのノードの間が通信できるか（18 台の 2 台の組 {tot} 組、1 週間の RSSI シートから）", fontsize=16, va="top")
    fig.text(0.01, 0.958, "線＝2 台のノードの組（2 方向をまとめた）。① は 2 方向のどちらかが判定に使えるだけの受信がある組。"
                          "② は受信の記録はあるが、窓の半分以上でデータがない組（地図・動画には入れていない）。③ は 1 回も受信の記録がない組。",
             fontsize=10, va="top", color="#555555")
    fl = D[D.group == "never"].dfloor.value_counts()
    fig.text(0.01, 0.115, f"通信できない組（③）は、2 階と 4 階の間が {int(fl.get(2, 0))} 組、となりの階どうしが {int(fl.get(1, 0))} 組、"
                         f"同じ階が {int(fl.get(0, 0))} 組。水平の距離の中央値は {D[D.group == 'never'].dist_h.median():.0f} m"
                         f"（使った組は {D[D.group == 'used'].dist_h.median():.0f} m）。",
             fontsize=11, va="top", color=INK)
    save(fig, "fig_lines3d_comm")
    plt.close(fig)
    D.to_csv(os.path.join(HERE, "t44_pairs_comm.csv"), index=False)


def main(which):
    J = H.judgement()
    keys, cols = pairs_of(J)
    paths, bowed = [], []
    for a, b in keys:
        p, hit = path(a, b)
        paths.append(p)
        if hit:
            bowed.append(f"{a}-{b} (through {','.join(map(str, hit))})")
    note(f"[pairs] directed links {len(J['links'])} -> node pairs {len(keys)} (both directions "
         f"{sum(len(c) == 2 for c in cols)}, one direction {sum(len(c) == 1 for c in cols)})")
    note(f"[pairs] drawn bowed (a third node lies on the straight line in the drawing): {len(bowed)}: " + "; ".join(bowed))
    if "figs" in which:
        fig_comm()
        fig_moments(J, keys, cols, paths)
    if "v4" in which:
        video_day(J, keys, cols, paths)
    if "v5" in which:
        week_summary(J, cols)
        video_week(J, keys, cols, paths)
    tag = "_".join(which)
    open(OUT.replace(".txt", f"_{tag}.txt") if which != ["figs", "v4", "v5"] else OUT, "w", encoding="utf-8").write(
        "\n".join(LINES) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["figs", "v4", "v5"])
