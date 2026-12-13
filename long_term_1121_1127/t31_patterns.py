# -*- coding: utf-8 -*-
"""
Task 31: pictures of WHERE and WHEN the judgement reacts, on the new map (t29) - several patterns. RSSI sheet only.
Judgement: t37 in four steps (10-min windows, SD in dB, T per link = 99th percentile of the weekend-daytime windows, reaction
above 1.1 T), through t30_heat.judgement().

Patterns
  fig_where_bands   heat on the floor plans per time band (class days 11/23-27; one panel weekend daytime)          [t30 heat]
  fig_where_nodes   the same bands, one circle per node: share of the node's links that react                       [no heat model]
  fig_where_hours   11/24 (Tue) and 11/21 (Sat) hour by hour, 7-21 h                                                 [t30 heat]
  fig_where_matrix  place x time of day (10-min steps), class days and weekend                                       [t30 heat]
  fig_where_3d      heat on the 3-D view for four bands                                                              [t30 heat]
  fig_where_days    9:00-18:40 of each day of the week                                                               [t30 heat]
  fig_links3d_new   t27 fig_short_links3d redrawn on the new map (node pairs reacting in >= 10 % of the windows)
  fig_day_links3d_new  t28 fig_short_day_links3d redrawn on the new map (11/24 in time order)
  fig_links3d_80min_new t27 fig_doc_links_3d_all (the earlier 80-min method, 11/24) redrawn on the new map
Band membership: windows lying wholly inside the band; breaks (10:40, 15:00, 16:50): windows that start from 5 min before
to 5 min after the start of the break. Shares leave out the link-windows without data.
Numbers: t31_where_numbers.txt
Run: python t31_patterns.py
"""
import os
import numpy as np
import pandas as pd

import t29_map as M
import t30_heat as H

OUT = os.path.join(M.HERE, "t31_where_numbers.txt")
LINES = []
VMAX = 0.4
PX = (-336, 286)
PY = (76, -114)


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:]) * 60


PERIODS = [("09:00", "10:40"), ("10:50", "12:30"), ("13:20", "15:00"), ("15:10", "16:50"), ("17:00", "18:40")]
BREAK_STARTS = ["10:40", "15:00", "16:50"]


def bands():
    return [("1限前（8:00〜9:00）", [("08:00", "09:00")], H.CLS),
            ("授業中（1〜4限）", PERIODS[:4], H.CLS),
            ("休み時間（10:40・15:00・16:50）", "breaks", H.CLS),
            ("昼休み（12:30〜13:20）", [("12:30", "13:20")], H.CLS),
            ("5限（17:00〜18:40）", [PERIODS[4]], H.CLS),
            ("5限後（18:40〜19:00）", [("18:40", "19:00")], H.CLS),
            ("夜（20:30〜24:00）", [("20:30", "23:59")], H.CLS),
            ("土日の昼（9:00〜18:40）", [("09:00", "18:40")], H.WE)]


def mask_of(J, spans, days):
    """windows lying wholly inside the spans; spans == "breaks": windows that start from 5 min before to 5 min after
    the start of a 10-min break (they cover at least about 5 min of the break)"""
    m = np.zeros(len(J["d"]), bool)
    if isinstance(spans, str):
        for a in BREAK_STARTS:
            m |= np.isin(J["d"], days) & (J["sec"] >= hm(a) - 300) & (J["sec"] <= hm(a) + 300)
        return m
    for a, b in spans:
        m |= H.window_inside(J, hm(a), hm(b), days)
    return m


def floor_ax(fig, rect, f, small=True, label=True, mute=True, names=False):
    ax = fig.add_axes(rect)
    M.draw_plan(ax, f, names=names, mute=mute, fs=6)
    ax.set_xlim(*PX); ax.set_ylim(*PY); ax.set_aspect("equal"); ax.axis("off")
    if label:
        ax.text(PX[0] + 2, PY[1] + 2, f"{f}F", ha="left", va="top", fontsize=8 if small else 11, color="#333333", zorder=40)
    return ax


def stack(fig, x, y, w, h, G, heat, title=None, node_size=55, node_fs=5.5, tfs=10):
    """three floors (4F on top) in the box x, y, w, h (figure fraction); heat may be None"""
    hh = h / 3
    ims = []
    for i, f in enumerate((4, 3, 2)):
        ax = floor_ax(fig, [x, y + (2 - i) * hh, w, hh * 0.97], f)
        if heat is not None:
            ims.append(H.draw_heat(ax, G, heat, f, vmax=VMAX))
        M.draw_nodes_plan(ax, f, size=node_size, fs=node_fs)
        if i == 0 and title:
            ax.set_title(title, fontsize=tfs, loc="left", pad=3)
    return ims


def colorbar(fig, im, rect, label="その場所を通るリンクのうち反応ありの割合"):
    cx = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cx, orientation="horizontal", ticks=[0, 0.1, 0.2, 0.3, 0.4])
    cb.ax.set_xticklabels(["0 %", "10 %", "20 %", "30 %", "40 % 以上"], fontsize=8.5)
    cb.set_label(label, fontsize=9)
    cb.outline.set_visible(False)


def share(J, m):
    """share of reaction among the link-windows in m that have data (no-data windows are left out)"""
    q = J["lab"][m]
    return float(np.mean(q[q >= 0] == 2) * 100) if (q >= 0).any() else np.nan


def heat_of(J, W, m):
    r, ok = H.band_rates(J, m)
    return H.heat(W, r, ok), share(J, m)


# ------------------------------------------------------------------ pattern 1
def fig_bands(J, G, W):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    fig = plt.figure(figsize=(17, 10.2))
    B = bands()
    note("[bands] all-link share and the five hottest places (heat, cells grouped by place)")
    im = None
    for k, (name, spans, days) in enumerate(B):
        r, c = divmod(k, 4)
        h, tot = heat_of(J, W, mask_of(J, spans, days))
        ims = stack(fig, 0.01 + c * 0.247, 0.5 - r * 0.455, 0.235, 0.40, G, h, title=f"{name}\n全体 {tot:.1f} %")
        im = ims[0]
        note(f"  {name}: all links {tot:.1f} %; " + ", ".join(f"{p} {v:.0%}" for p, v in top_places(G, h)))
    colorbar(fig, im, [0.30, 0.035, 0.3, 0.014])
    H.key(fig, 0.64, 0.036, fs=9.5)
    fig.text(0.01, 0.995, "どこが反応しているか（地図の上の色）：時間帯ごと（11/23〜27 の平均。右下だけ土日）", fontsize=15, va="top")
    fig.text(0.01, 0.97, "色＝その場所を通るリンク（2 台のノードを結ぶ電波の通り道）のうち、反応ありになった割合。"
                         "青＝反応なし（2 % 以下。人のいない時間のふつうの値）。灰色＝通るリンクが 3 本未満で分からない場所。○＝ノード。", fontsize=9.5, va="top", color="#555555")
    save(fig, "fig_where_bands")


PLACE_RULES = [  # (place name, floors, test on (shape id, x)); first match wins
    ("教室 x251", lambda i, x: i.startswith("R_X51")),
    ("教室 x274（4F は番号なし）", lambda i, x: i.startswith("R_X74")),
    ("教室 x242・x241（4F は院生室・5441）", lambda i, x: i.startswith("R_X42") or i.startswith("R_X41")),
    ("教室 x261・x262", lambda i, x: i.startswith("R_X61")),
    ("西のホール・階段・EV", lambda i, x: i.startswith("W_HALL") or i in ("W_EV", "W_ST3")),
    ("北側の部屋と廊下", lambda i, x: i.startswith("N_")),
    ("中央の廊下・WC・EV", lambda i, x: i in ("C_WC", "C_EV", "C_CORR_N", "C_ST1", "M_CORR") or i.startswith("V_CORR")
     or (i == "C_CORR" and x < 20)),
    ("中央〜東の廊下・階段", lambda i, x: i == "CE_ST" or (i == "C_CORR" and x >= 20)),
    ("東の廊下・WC・EV", lambda i, x: i in ("E_CORR_V", "E_WC", "E_EV", "E_ST_N", "E_R_N", "E_R_S")),
    ("東の研究室", lambda i, x: i.startswith("E_LAB") or i in ("E_CORR_H", "E_ST_E")),
]


def place_of_cells(G):
    zid, zs = H.zones(G)
    out = np.full(len(G["x"]), -1)
    names = [p for p, _ in PLACE_RULES]
    for c in range(len(G["x"])):
        if zid[c] < 0:
            continue
        sid = zs[zid[c]]["id"]
        for k, (_, rule) in enumerate(PLACE_RULES):
            if rule(sid, G["x"][c]):
                out[c] = k
                break
    return out, names


_PC = {}


def top_places(G, h, n=5):
    if "p" not in _PC:
        _PC["p"] = place_of_cells(G)
    pc, names = _PC["p"]
    vals = []
    for f in M.FLOORS:
        for k, nm in enumerate(names):
            m = (pc == k) & (G["floor"] == f) & np.isfinite(h)
            if m.sum() >= 8:
                vals.append((f"{f}F {nm}", float(np.mean(h[m]))))
    return sorted(vals, key=lambda kv: -kv[1])[:n]


# ------------------------------------------------------------------ pattern 2
def node_area(v):
    return 30 + 1500 * (0 if not np.isfinite(v) else min(v, VMAX))


def fig_nodes(J):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    links = [str(x) for x in J["links"]]
    ends = [tuple(map(int, Lk.split("-"))) for Lk in links]
    fig = plt.figure(figsize=(17, 10.2))
    cmap = H.heat_cmap()
    for k, (name, spans, days) in enumerate(bands()):
        r, c = divmod(k, 4)
        m = mask_of(J, spans, days)
        rate, ok = H.band_rates(J, m)
        node_val = {}
        for n in M.NODES:
            idx = [i for i, (a, b) in enumerate(ends) if n in (a, b) and ok[i]]
            node_val[n] = float(np.mean(rate[idx])) if idx else np.nan
        top = sorted(((v, n) for n, v in node_val.items() if np.isfinite(v)), reverse=True)[:5]
        note(f"[nodes] {name}: " + ", ".join(f"node {n} {v:.0%}" for v, n in top))
        x0, y0, w, h = 0.01 + c * 0.247, 0.5 - r * 0.455, 0.235, 0.40
        hh = h / 3
        for i, f in enumerate((4, 3, 2)):
            ax = floor_ax(fig, [x0, y0 + (2 - i) * hh, w, hh * 0.97], f)
            for n, d in M.NODES.items():
                if d["floor"] != f:
                    continue
                v = node_val[n]
                s = node_area(v)
                ax.scatter([d["x"]], [d["y"]], s=s, color=cmap(float(np.clip(v / VMAX, 0, 1))) if np.isfinite(v) else "#dddddd",
                           edgecolor="#7a2a05", lw=0.8, zorder=20, alpha=0.9)
                ax.text(d["x"], d["y"], str(n), fontsize=6, ha="center", va="center", zorder=21)
            if i == 0:
                ax.set_title(f"{name}\n全体 {share(J, m):.1f} %", fontsize=10, loc="left", pad=3)
    ax = fig.add_axes([0.38, 0.01, 0.26, 0.05]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for j, v in enumerate([0.01, 0.05, 0.1, 0.2, 0.4]):
        ax.scatter([0.06 + j * 0.19], [0.5], s=node_area(v), color=cmap(float(v / VMAX)), edgecolor="#7a2a05", lw=0.8)
        ax.text(0.06 + j * 0.19 + 0.045, 0.5, f"{v:.0%}" + ("（青）" if v <= H.QUIET else ""), va="center", fontsize=9)
    fig.text(0.01, 0.995, "ノードごとに見る：そのノードにつながるリンクのうち反応ありの割合（円が大きく濃いほど多い）", fontsize=15, va="top")
    fig.text(0.01, 0.97, "地図の上の色（ヒートマップ）を使わない見方です。11/23〜27 の平均（右下だけ土日）。"
                         "40 % 以上はすべて同じ大きさ・同じ色です。2 % 以下（人のいない時間のふつうの値）は青です。", fontsize=9.5, va="top", color="#555555")
    save(fig, "fig_where_nodes")


# ------------------------------------------------------------------ pattern 3
def fig_hours(J, G, W):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    for day, tag, title in (("2026-11-24", "1124", "11/24（火）"), ("2026-11-21", "1121", "11/21（土）")):
        fig = plt.figure(figsize=(21, 9.0))
        im = None
        for k, hr in enumerate(range(7, 21)):
            r, c = divmod(k, 7)
            m = (J["d"] == day) & (J["sec"] >= hr * 3600) & (J["sec"] < (hr + 1) * 3600)
            h, tot = heat_of(J, W, m)
            note(f"[hours] {day} {hr}:00-{hr + 1}:00: all links {tot:.1f} %")
            ims = stack(fig, 0.005 + c * 0.142, 0.505 - r * 0.47, 0.137, 0.42, G, h, title=f"{hr}:00〜{hr + 1}:00　{tot:.1f} %",
                        node_size=28, node_fs=0, tfs=10)
            im = ims[0]
        colorbar(fig, im, [0.30, 0.03, 0.3, 0.014])
        H.key(fig, 0.64, 0.040, fs=9.5)
        fig.text(0.01, 0.995, f"{title}を 1 時間ごとに：どこが反応しているか", fontsize=15, va="top")
        fig.text(0.01, 0.965, "各パネルの数字＝その 1 時間に始まる窓で反応ありになったリンクの割合（全体）。各パネルは上から 4F・3F・2F。○＝ノード（番号は省略）。",
                 fontsize=9.5, va="top", color="#555555")
        save(fig, f"fig_where_hours_{tag}")


# ------------------------------------------------------------------ pattern 4
def fig_matrix(J, G, W):
    import matplotlib.pyplot as plt
    from common import save, GRID
    M._font()
    pc, names = place_of_cells(G)
    step = 600
    t0, t1 = 6 * 3600, 22 * 3600
    edges = np.arange(t0, t1 + 1, step)
    rows = [(f, k) for f in (4, 3, 2) for k in range(len(names))]
    A = {}
    for tag, days in (("class", H.CLS), ("weekend", H.WE)):
        mat = np.full((len(rows), len(edges) - 1), np.nan)
        for j in range(len(edges) - 1):
            m = np.isin(J["d"], days) & (J["sec"] >= edges[j]) & (J["sec"] < edges[j + 1])
            h, _ = heat_of(J, W, m)
            for i, (f, k) in enumerate(rows):
                cm = (pc == k) & (G["floor"] == f) & np.isfinite(h)
                if cm.sum() >= 8:
                    mat[i, j] = np.mean(h[cm])
        A[tag] = mat
    keep = [i for i in range(len(rows)) if np.isfinite(A["class"][i]).mean() > 0.5]
    fig = plt.figure(figsize=(16, 12.5))
    for p, (tag, title) in enumerate((("class", "(a) 授業のある日（11/23〜27 の平均）"), ("weekend", "(b) 土日（11/21・22 の平均）"))):
        ax = fig.add_axes([0.24, 0.505 - p * 0.465, 0.70, 0.40])
        mat = A[tag][keep]
        im = ax.imshow(mat, aspect="auto", cmap=H.heat_cmap(0.3), vmin=0, vmax=0.3, interpolation="nearest",
                       extent=[t0 / 3600, t1 / 3600, len(keep), 0])
        ax.set_facecolor("#f3f3f3")
        ax.set_yticks(np.arange(len(keep)) + 0.5)
        ax.set_yticklabels([f"{rows[i][0]}F  {names[rows[i][1]]}" for i in keep], fontsize=8.5)
        prev = None
        for yi, i in enumerate(keep):
            if prev is not None and rows[i][0] != prev:
                ax.axhline(yi, color="#555555", lw=1.2)
            prev = rows[i][0]
        for a, b in PERIODS:
            for x in (hm(a) / 3600, hm(b) / 3600):
                ax.axvline(x, color="#888888", lw=0.5, ls=":")
        ax.set_xticks(range(6, 23)); ax.set_xlim(t0 / 3600, t1 / 3600)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_title(title, loc="left", fontsize=12, pad=20)
        if p == 1:
            ax.set_xlabel("時刻（窓の最初の時刻、10 分ごと）", fontsize=10)
        for k, (a, b) in enumerate(PERIODS):
            ax.text((hm(a) + hm(b)) / 7200, -0.4, f"{k + 1}限", ha="center", va="bottom", fontsize=9, color="#555555")
    cx = fig.add_axes([0.955, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cx, ticks=[0, 0.1, 0.2, 0.3]); cb.ax.set_yticklabels(["0 %", "10 %", "20 %", "30 % 以上"], fontsize=9)
    cb.set_label("その場所を通るリンクのうち反応ありの割合", fontsize=9)
    fig.text(0.01, 0.995, "場所 × 時刻：どの場所が、いつ反応しているか", fontsize=15, va="top")
    fig.text(0.01, 0.973, "場所は地図の部屋や廊下をまとめたもの（x は階の数字：2F なら 5251、3F なら 5351）。点線＝1〜5 限の始まりと終わり。"
                          "青＝反応なし（2 % 以下）。灰色＝通るリンクが少なく分からない時間。", fontsize=9.5, va="top", color="#555555")
    H.key(fig, 0.70, 0.957, fs=9.5)
    save(fig, "fig_where_matrix")
    note("[matrix] class days, mean over 9:00-18:40 per place")
    j0, j1 = (9 * 3600 - t0) // step, (int(18.67 * 3600) - t0) // step
    for i in keep:
        note(f"  {rows[i][0]}F {names[rows[i][1]]}: class {np.nanmean(A['class'][i, j0:j1]):.1%}, weekend {np.nanmean(A['weekend'][i, j0:j1]):.1%}")


# ------------------------------------------------------------------ pattern 5
def fig_3d(J, G, W):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from common import save
    M._font()
    sel = [b for b in bands() if b[0].startswith(("授業中", "休み時間", "昼休み", "土日"))]
    fig = plt.figure(figsize=(17, 13))
    cmap = H.heat_cmap()
    half = H.CELL / 2
    for k, (name, spans, days) in enumerate(sel):
        r, c = divmod(k, 2)
        ax = fig.add_axes([0.01 + c * 0.49, 0.5 - r * 0.46, 0.48, 0.42])
        M.draw_3d(ax, names=False, mute=True, nodes=False, floor_labels=(c == 0))
        h, tot = heat_of(J, W, mask_of(J, spans, days))
        ok = np.isfinite(h)
        polys, cols = [], []
        for x, y, f, v in zip(G["x"][ok], G["y"][ok], G["floor"][ok], h[ok]):
            u, w = M.proj([x - half, x + half, x + half, x - half], [y - half, y - half, y + half, y + half], f)
            polys.append(np.c_[u, w]); cols.append(cmap(float(np.clip(v / VMAX, 0, 1))))  # float: an int 1 would be read as a colour index
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="none", zorder=8))
        M.draw_nodes_3d(ax, size=150, fs=7.5)
        ax.set_title(f"{name}　全体 {tot:.1f} %", fontsize=12, loc="left")
    fig.text(0.01, 0.995, "ななめ上から見た、どこが反応しているか（11/23〜27 の平均。右下だけ土日）", fontsize=15, va="top")
    fig.text(0.01, 0.975, "色の意味は平面の図と同じです（その場所を通るリンクのうち反応ありの割合、濃いほど多い。"
                          "青＝反応なし。通るリンクが 3 本未満の所は色をつけていません）。", fontsize=9.5, va="top", color="#555555")
    import matplotlib as mpl
    colorbar(fig, mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, VMAX), cmap=cmap), [0.30, 0.03, 0.3, 0.012])
    H.key(fig, 0.64, 0.045, fs=9.5)
    save(fig, "fig_where_3d")


# ------------------------------------------------------------------ pattern 6
def fig_days(J, G, W):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    days = H.WE + H.CLS
    lab = {"2026-11-21": "11/21（土）", "2026-11-22": "11/22（日）", "2026-11-23": "11/23（月・祝、授業あり）",
           "2026-11-24": "11/24（火）", "2026-11-25": "11/25（水）", "2026-11-26": "11/26（木）", "2026-11-27": "11/27（金）"}
    fig = plt.figure(figsize=(21, 5.8))
    im = None
    for k, day in enumerate(days):
        h, tot = heat_of(J, W, mask_of(J, [("09:00", "18:40")], [day]))
        note(f"[days] {day} 9:00-18:40: all links {tot:.1f} %")
        ims = stack(fig, 0.005 + k * 0.142, 0.1, 0.137, 0.76, G, h, title=f"{lab[day]}\n全体 {tot:.1f} %", node_size=28, node_fs=0)
        im = ims[0]
    colorbar(fig, im, [0.30, 0.045, 0.3, 0.025])
    H.key(fig, 0.64, 0.075, fs=9.5)
    fig.text(0.01, 0.995, "日ごとに見る：9:00〜18:40 にどこが反応したか", fontsize=15, va="top")
    save(fig, "fig_where_days")


# ------------------------------------------------------------------ redrawn link figures on the new map
LEVELS = [(0.40, "#c2410c", 3.2, "40 % 以上"), (0.20, "#f59e5b", 2.1, "20〜40 %"), (0.10, "#fcd3ad", 1.4, "10〜20 %")]


def draw_pairs_new(ax, sh):
    n = {"same": 0, "between": 0}
    for (u, v), s in sorted(sh.items(), key=lambda kv: np.nan_to_num(kv[1])):
        if not np.isfinite(s) or s < LEVELS[-1][0]:
            continue
        for lv, col, lw, _ in LEVELS:
            if s >= lv:
                M.link_3d(ax, u, v, color=col, lw=lw, zorder=20 + s, solid_capstyle="round")
                break
        n["same" if M.NODES[u]["floor"] == M.NODES[v]["floor"] else "between"] += 1
    return n


def lab_float(J):
    return np.where(J["lab"] >= 0, J["lab"], np.nan).astype(float)


def legend_levels(fig, title="その時間帯の窓のうち反応ありの割合（2 方向の平均）"):
    import matplotlib.lines as mlines
    hs = [mlines.Line2D([], [], color=col, lw=lw, label=lab_) for _, col, lw, lab_ in LEVELS]
    fig.legend(handles=hs, loc="lower right", fontsize=10, frameon=False, ncol=3, title=title, title_fontsize=10,
               bbox_to_anchor=(0.99, 0.0))


def fig_links3d_new(J):
    import matplotlib.pyplot as plt
    import t27_timeline_links as T27
    from mlfeat import covered
    from common import save
    M._font()
    lab = lab_float(J); links = [str(x) for x in J["links"]]; d = J["d"]; sec = J["sec"]
    lo, hi = covered(sec, 17)
    panels = [(f"{n}（{a}〜{b}）", T27.band_mask(lo, hi, d, H.CLS, a, b)) for n, a, b in T27.BANDS]
    panels.append(("休み時間（10:40・15:00・16:50）", mask_of(J, "breaks", H.CLS)))
    panels.append(("土日の昼（9:00〜18:40）", T27.band_mask(lo, hi, d, H.WE, "09:00", "18:40")))
    fig = plt.figure(figsize=(20, 8.6))
    for i, (title, m) in enumerate(panels):
        r, c = divmod(i, 5)
        ax = fig.add_axes([c * 0.2, 0.49 - r * 0.45, 0.2, 0.39])
        M.draw_3d(ax, names=False, mute=True, nodes=False, floor_labels=(c == 0))
        n = draw_pairs_new(ax, T27.pair_shares(lab, links, m))
        M.draw_nodes_3d(ax, size=95, fs=6.5)
        tot = share(J, m)
        note(f"[links bands] {title}: all {tot:.1f} %, pairs >= 10 % {n['same'] + n['between']} (same floor {n['same']}, between {n['between']})")
        ax.set_title(f"{title}　全体 {tot:.1f} %\n10 % 以上 {n['same'] + n['between']} 組（同じ階 {n['same']}・階をまたぐ {n['between']}）",
                     fontsize=10, loc="left")
    legend_levels(fig)
    fig.text(0.01, 0.995, "どのノードの間が、いつ反応したか（10 分の窓、11/23〜27 の平均。右下だけ土日）", fontsize=15, va="top")
    save(fig, "fig_links3d_new")


def fig_day_links3d_new(J):
    import matplotlib.pyplot as plt
    import t28_day_fluct as T28
    import t27_timeline_links as T27
    from mlfeat import covered
    from common import save
    M._font()
    lab = lab_float(J); links = [str(x) for x in J["links"]]; d = J["d"]; sec = J["sec"]
    lo, hi = covered(sec, 17)
    fig = plt.figure(figsize=(22, 8.8))
    for i, (kind, n, a, b) in enumerate(T28.day_bands()):
        r, c = divmod(i, 6)
        m = T28.band_window_mask(kind, a, b, d, sec, lo, hi, "2026-11-24")
        ax = fig.add_axes([c / 6, 0.49 - r * 0.45, 1 / 6, 0.39])
        M.draw_3d(ax, names=False, mute=True, nodes=False, floor_labels=(c == 0))
        k = draw_pairs_new(ax, T27.pair_shares(lab, links, m))
        M.draw_nodes_3d(ax, size=80, fs=6)
        tot = share(J, m)
        when = f"{a}〜{b}" if kind == "inside" else f"{a} をまたぐ窓"
        if b == "23:59":
            when = f"{a}〜24:00"
        ax.set_title(f"{i + 1}. {n}（{when}）\n全体 {tot:.1f} %　10 % 以上 {k['same'] + k['between']} 組", fontsize=10, loc="left")
        top = sorted(((s_, p_) for p_, s_ in T27.pair_shares(lab, links, m).items() if np.isfinite(s_)), reverse=True)[:5]
        note(f"[links 11/24] {i + 1}. {n} ({when}): all {tot:.1f} %, pairs >= 10 % {k['same'] + k['between']}; top "
             + ", ".join(f"{a}-{b} {s_:.0%}" for s_, (a, b) in top))
    legend_levels(fig)
    fig.text(0.01, 0.995, "11/24（火）を時間の順に：どのノードの間が反応したか（10 分の窓、階をまたぐ線も）", fontsize=15, va="top")
    save(fig, "fig_day_links3d_new")


def fig_links3d_80min_new():
    import matplotlib.pyplot as plt
    from mlfeat import TT_CORE
    from common import save
    M._font()
    R = pd.read_csv(os.path.join(M.HERE, "t24_links_periods.csv"))
    U = pd.read_csv(os.path.join(M.HERE, "t24_links_summary.csv")); U = U[U.usable]
    import matplotlib.lines as mlines
    fig = plt.figure(figsize=(20, 5.2))
    for i, (a, b) in enumerate(TT_CORE):
        p = i + 1
        ax = fig.add_axes([i * 0.2, 0.1, 0.2, 0.72])
        M.draw_3d(ax, names=False, mute=True, nodes=False, floor_labels=(i == 0))
        q = R[(R.day == "2026-11-24") & (R.period == p) & R.link.isin(U.link)].set_index("link")["label_max_ev_we"]
        pairs = {}
        for Lk, lb in q.items():
            u, v = map(int, Lk.split("-"))
            pairs.setdefault(tuple(sorted((u, v))), []).append(lb)
        n = {"same": 0, "between": 0}
        for (u, v), labs in pairs.items():
            nr = labs.count("reaction")
            if nr == 0:
                continue
            strong = nr == 2 or len(labs) == 1
            M.link_3d(ax, u, v, color="#c2410c" if strong else "#f59e5b", lw=3.0 if strong else 1.8, zorder=20, solid_capstyle="round")
            n["same" if M.NODES[u]["floor"] == M.NODES[v]["floor"] else "between"] += 1
        M.draw_nodes_3d(ax, size=95, fs=6.5)
        ax.set_title(f"{p} 限（{a}〜{b}）反応あり {int((q == 'reaction').sum())} 本\n組で数えると 同じ階 {n['same']}・階をまたぐ {n['between']}",
                     fontsize=10.5, loc="left")
    hs = [mlines.Line2D([], [], color="#c2410c", lw=3.0, label="2 方向とも反応あり（片方向しか測れていない組はその 1 本で反応あり）"),
          mlines.Line2D([], [], color="#f59e5b", lw=1.8, label="片方向だけ反応あり")]
    fig.legend(handles=hs, loc="lower right", fontsize=10, frameon=False, ncol=2, bbox_to_anchor=(0.99, 0.0))
    fig.text(0.01, 0.02, "前の方法（80 分の窓、11/24（火））。各限の中央 80 分。", fontsize=10, color="#555555")
    save(fig, "fig_links3d_80min_new")


def quiet_check(J, W):
    """how the heat looks at empty times: the basis of the blue (H.QUIET) level"""
    import t32_video as V
    def pct(h, name):
        v = h[np.isfinite(h)]
        note(f"  {name}: cells {len(v)}; = 0 {np.mean(v == 0):.1%}, <= 1 % {np.mean(v <= 0.01):.1%}, <= 2 % {np.mean(v <= 0.02):.1%}; "
             f"median {np.percentile(v, 50) * 100:.2f} %, p99 {np.percentile(v, 99) * 100:.2f} %, max {v.max() * 100:.1f} %")
    note(f"[quiet] heat per cell; blue at or below {H.QUIET:.0%}")
    for name, spans, days in bands():
        r, ok = H.band_rates(J, mask_of(J, spans, days))
        pct(H.heat(W, r, ok), "band " + name)
    for name, m in (("video frames, class-day night 0-6 h", np.isin(J["d"], H.CLS) & (J["sec"] < 6 * 3600)),
                    ("video frames, weekend 9:00-18:40", np.isin(J["d"], H.WE) & (J["sec"] >= 9 * 3600) & (J["sec"] < hm("18:40"))),
                    ("video frames, class periods 1-4", mask_of(J, PERIODS[:4], H.CLS))):
        idx = np.where(m)[0][::5]
        h, _ = V.series(J, W, idx, 2)
        pct(h.ravel(), name + " (every 5th window, mean of +-2 windows)")


def main():
    J, G, W = H.setup()
    LINES.clear()
    fig_bands(J, G, W)
    fig_nodes(J)
    fig_hours(J, G, W)
    fig_matrix(J, G, W)
    fig_3d(J, G, W)
    fig_days(J, G, W)
    fig_links3d_new(J)
    fig_day_links3d_new(J)
    fig_links3d_80min_new()
    quiet_check(J, W)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print("ok")


if __name__ == "__main__":
    main()
