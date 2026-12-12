# -*- coding: utf-8 -*-
"""
Task 30: WHERE on the map the judgement reacts - a heat map on the floor plans. RSSI sheet only.

Judgement: t26 (window 17 samples about 10 min, shift 36 s, stamped at the FIRST sample, SD ratio, T = 99th percentile of
the no-class windows, reaction above 1.1 T; weekend judged with that day left out of T). Cached in _cache_t26_judgement.npz.

From links to places (an estimate, in the spirit of radio tomographic imaging):
  - each floor is cut into square cells of CELL map units (only cells inside the building outline of building_layout.csv);
  - a link "passes" a cell when the cell lies inside the ellipsoid around the straight line between its two nodes:
        dist(cell, node a) + dist(cell, node b) <= dist(a, b) + LAMBDA
    in 3-D, the floors being FLOOR_H map units apart (one map unit is roughly 0.16 m, so 25 units is about 4 m);
  - heat of a cell at a time = share of the links passing the cell that are "reaction" at that time
    (links without data at that time are left out; cells passed by fewer than MIN_LINKS links are not coloured).
So the heat says: "of the radio paths over this spot, this share reacted". It is not a count of people, and a spot where
only long links pass is blurred.

Run: python t30_heat.py   (builds the caches and prints the coverage)
"""
import os
import numpy as np
import pandas as pd

import mlfeat
import t29_map as M

mlfeat.ALIGN = "start"   # windows are stamped at their FIRST sample, as in t24-t28 (covered() depends on this)

HERE = M.HERE
CACHE = os.path.join(HERE, "_cache_t26_judgement.npz")
WCACHE = os.path.join(HERE, "_cache_t30_weights.npz")
CELL = 4.0
LAMBDA = 12.0
FLOOR_H = 25.0
MIN_LINKS = 3
WE = ["2026-11-21", "2026-11-22"]
CLS = ["2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]


def judgement(refresh=False):
    """t (datetime64[s]), d (str day), sec, links, lab (int8: 0 none, 1 unsure, 2 reaction, -1 no data),
    v (log2 SD ratio), T (log2 threshold per link)"""
    if os.path.exists(CACHE) and not refresh:
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    import t26_short_windows as S
    from common import category
    t, X, links, d, sec, res = S.run()
    r = res[(17, "sd", 99)]
    lab = np.where(np.isfinite(r["lab"]), r["lab"], -1).astype(np.int8)
    tt = pd.DatetimeIndex(t)
    v = S.indicators(X, links, 17, category(tt) == "weekend_day")["sd"].astype(np.float32)
    out = dict(t=np.asarray(tt.values, "datetime64[s]"), d=np.asarray(d, dtype="U10"), sec=np.asarray(sec, np.int32),
               links=np.asarray(links, dtype="U8"), lab=lab, v=v, T=np.asarray(r["T"], np.float32))
    np.savez_compressed(CACHE, **out)
    return out


def grid():
    xs = np.arange(M.XLIM[0] + 40, M.XLIM[1], CELL) + CELL / 2     # the plan starts at x = -330
    ys = np.arange(M.YLIM[0], M.YLIM[1], CELL) + CELL / 2
    GX, GY = np.meshgrid(xs, ys)
    cells = []
    for f in M.FLOORS:
        m = M.inside_building(GX, GY, f)
        iy, ix = np.where(m)
        cells.append(np.c_[np.full(len(ix), f), GX[iy, ix], GY[iy, ix], iy, ix])
    C = np.vstack(cells)
    return dict(xs=xs, ys=ys, floor=C[:, 0].astype(int), x=C[:, 1], y=C[:, 2], iy=C[:, 3].astype(int), ix=C[:, 4].astype(int))


def node_xyz(n):
    d = M.NODES[int(n)]
    return np.array([d["x"], d["y"], (d["floor"] - 2) * FLOOR_H])


def weights(links, G, lam=LAMBDA):
    P = np.c_[G["x"], G["y"], (G["floor"] - 2) * FLOOR_H]
    W = np.zeros((len(links), len(P)), bool)
    for i, Lk in enumerate(links):
        a, b = map(int, str(Lk).split("-"))
        A, B = node_xyz(a), node_xyz(b)
        dab = np.linalg.norm(A - B)
        W[i] = np.linalg.norm(P - A, axis=1) + np.linalg.norm(P - B, axis=1) <= dab + lam
    return W


def setup(refresh=False):
    J = judgement()
    G = grid()
    import hashlib
    files = hashlib.md5(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("building_layout.csv", "building_nodes.csv")))
    key = f"{CELL}_{LAMBDA}_{FLOOR_H}_{len(J['links'])}_{files.hexdigest()[:12]}"     # a changed map rebuilds the weights
    if os.path.exists(WCACHE) and not refresh:
        z = np.load(WCACHE)
        if str(z["key"]) == key and z["W"].shape[1] == len(G["x"]):
            return J, G, z["W"]
    W = weights(J["links"], G)
    np.savez_compressed(WCACHE, W=W, key=key)
    return J, G, W


def heat(W, r, valid):
    """r, valid: (links,) or (links, k) -> heat per cell (cells,) or (cells, k); NaN where too few links"""
    Wf = W.astype(np.float32)
    num = Wf.T @ np.nan_to_num(np.asarray(r, np.float32) * valid)
    den = Wf.T @ np.asarray(valid, np.float32)
    h = num / np.where(den > 0, den, np.nan)
    h[den < MIN_LINKS] = np.nan
    return h


def band_rates(J, mask):
    """per-link share of windows in mask that are reaction; valid if the link has data there"""
    L = J["lab"][mask]
    ok = L >= 0
    n = ok.sum(0)
    r = np.where(n > 0, (L == 2).sum(0) / np.maximum(n, 1), np.nan)
    return r, n > 0


def window_inside(J, a, b, days, L=17):
    from mlfeat import covered
    lo, hi = covered(J["sec"], L)
    return np.isin(J["d"], days) & (lo >= a) & (hi < b)


def to_image(G, h, floor):
    img = np.full((len(G["ys"]), len(G["xs"])), np.nan)
    m = G["floor"] == floor
    img[G["iy"][m], G["ix"][m]] = h[m]
    return img


def extent(G):
    return [G["xs"][0] - CELL / 2, G["xs"][-1] + CELL / 2, G["ys"][-1] + CELL / 2, G["ys"][0] - CELL / 2]


def zones(G):
    """shape index per cell (the first shape of the floor containing it, rooms before corridors)"""
    out = np.full(len(G["x"]), -1)
    names = []
    for f in M.FLOORS:
        for r in sorted(M.shapes(f), key=lambda r: M.ORDER.index(r["kind"]), reverse=True):
            m = (G["floor"] == f) & (G["x"] >= r["x0"]) & (G["x"] <= r["x1"]) & (G["y"] >= r["y0"]) & (G["y"] <= r["y1"]) & (out < 0)
            if m.any():
                out[m] = len(names)
                names.append(dict(floor=f, id=r["id"], kind=r["kind"], name=r["name"], x=(r["x0"] + r["x1"]) / 2, y=(r["y0"] + r["y1"]) / 2))
    return out, names


QUIET = 0.02   # at or below this share a place is drawn blue: "no reaction", the level of the times without people
#                (no-class nights and weekend daytime: 99 % of the cells are at or below 1.4 %, the highest 3.0 %)
QUIET_COLOR = (0.23, 0.47, 0.76)
UNKNOWN_COLOR = "#d9d9d9"


def heat_cmap(vmax=0.4, quiet=QUIET):
    """0 .. quiet: blue (no reaction, as in the empty building), then pale yellow -> orange -> dark red up to vmax"""
    from matplotlib.colors import LinearSegmentedColormap
    q = quiet / vmax
    c = [(0.00, QUIET_COLOR + (0.72,)), (q * 0.5, (0.50, 0.69, 0.89, 0.58)), (q, (0.84, 0.91, 0.98, 0.42)),
         (q + 0.015, (1.00, 0.96, 0.80, 0.42)), (max(q + 0.04, 0.12), (1.00, 0.90, 0.55, 0.60)),
         (0.30, (0.99, 0.70, 0.30, 0.80)), (0.60, (0.93, 0.35, 0.13, 0.90)), (1.00, (0.55, 0.05, 0.05, 0.95))]
    cm = LinearSegmentedColormap.from_list("heat", [(p, col) for p, col in c])
    cm.set_bad((0, 0, 0, 0))
    return cm


def key(fig, x, y, fs=9.5, row=False, short=False, dx=0.2, sw=0.012, sh=0.014):
    """the two colours that are not on the colour bar: blue = no reaction, grey = unknown (figure coordinates).
    row=True puts them side by side (dx apart), else one under the other"""
    import matplotlib.patches as mp
    if short:
        items = [(QUIET_COLOR + (0.72,), f"青＝反応なし（{QUIET * 100:.0f} % 以下）"), (UNKNOWN_COLOR, "灰色＝分からない")]
    else:
        items = [(QUIET_COLOR + (0.72,), f"青＝反応なし（{QUIET * 100:.0f} % 以下。人のいない土日の昼や夜と同じくらい）"),
                 (UNKNOWN_COLOR, "灰色＝分からない（上を通る線が 3 本未満）")]
    for k, (col, text) in enumerate(items):
        xx, yy = (x + k * dx, y) if row else (x, y - k * 0.024)
        fig.patches.append(mp.Rectangle((xx, yy - sh / 2), sw, sh, transform=fig.transFigure, facecolor=col,
                                        edgecolor="#888888", lw=0.5))
        fig.text(xx + sw + 0.004, yy, text, fontsize=fs, va="center", color="#333333")


def draw_heat(ax, G, h, floor, vmax=0.4, zorder=5, uncovered=True):
    """heat on a 2-D plan drawn by t29_map.draw_plan; cells passed by too few links are dotted grey"""
    img = to_image(G, h, floor)
    im = ax.imshow(img, extent=extent(G), cmap=heat_cmap(vmax), vmin=0, vmax=vmax, zorder=zorder, interpolation="bilinear")
    if uncovered:
        unc = np.full(img.shape, np.nan)
        m = G["floor"] == floor
        miss = ~np.isfinite(h[m])
        unc[G["iy"][m][miss], G["ix"][m][miss]] = 1
        ax.imshow(unc, extent=extent(G), cmap=__import__("matplotlib.colors", fromlist=["x"]).ListedColormap([UNKNOWN_COLOR]),
                  alpha=0.55, zorder=zorder - 0.5, interpolation="nearest")
    return im


def fig_how(J, G, W):
    """how the heat is made: the cells one link passes (same floor, between floors) and the number of links per cell"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from common import save
    M._font()
    links = [str(x) for x in J["links"]]
    PX, PY = (-336, 286), (76, -114)

    def panel(rect, f, title=None):
        ax = fig.add_axes(rect)
        M.draw_plan(ax, f, names=False, mute=True, fs=6)
        ax.set_xlim(*PX); ax.set_ylim(*PY); ax.set_aspect("equal"); ax.axis("off")
        ax.text(PX[0] + 2, PY[1] + 4, f"{f}F", fontsize=12, va="top")
        if title:
            ax.set_title(title, fontsize=12.5, loc="left")
        return ax

    def cells(ax, lk, f, col):
        w = W[links.index(lk)].astype(float)
        w[w == 0] = np.nan
        ax.imshow(to_image(G, w, f), extent=extent(G), cmap=ListedColormap([col]), alpha=0.6, zorder=6, interpolation="nearest")

    fig = plt.figure(figsize=(16, 10.5))
    ax = panel([0.01, 0.55, 0.48, 0.33], 2, "(a) 同じ階のリンク 9→8：2 台を結ぶ線のまわりの、細長いだ円の中のマス")
    cells(ax, "9-8", 2, "#257de0")
    ax.plot([M.NODES[9]["x"], M.NODES[8]["x"]], [M.NODES[9]["y"], M.NODES[8]["y"]], color="#1d4e89", lw=1.5, zorder=15)
    M.draw_nodes_plan(ax, 2, size=260, fs=10)
    for i, f in enumerate((3, 2)):
        ax = panel([0.51, 0.72 - i * 0.17, 0.48, 0.16], f,
                   "(b) 階をまたぐリンク 8→13：8 は 2F の中央の廊下、13 は 3F の教室 5351\n"
                   "上下の階の両方のマスを通る（真上・真下のリンク 13→9 などは、ノードのすぐそばしか通らない）" if i == 0 else None)
        cells(ax, "8-13", f, "#c2410c")
        ax.plot([M.NODES[8]["x"], M.NODES[13]["x"]], [M.NODES[8]["y"], M.NODES[13]["y"]], color="#7a2a05", lw=1.2, ls="--", zorder=15)
        M.draw_nodes_plan(ax, f, size=200, fs=9)
    lab = ["4F", "3F", "2F"]
    n = W.sum(0).astype(float)
    im = None
    for i, f in enumerate((4, 3, 2)):
        ax = panel([0.01 + i * 0.33, 0.12, 0.32, 0.3], f, "(c) 1 つのマスを通るリンクの数" if i == 0 else None)
        v = np.where(n >= MIN_LINKS, n, np.nan)
        im = ax.imshow(to_image(G, v, f), extent=extent(G), cmap="Purples", vmin=0, vmax=30, alpha=0.85, zorder=6, interpolation="nearest")
        u = np.where(n < MIN_LINKS, 1.0, np.nan)
        ax.imshow(to_image(G, u, f), extent=extent(G), cmap=ListedColormap(["#9a9a9a"]), alpha=0.6, zorder=6, interpolation="nearest")
        M.draw_nodes_plan(ax, f, size=90, fs=6.5)
    cx = fig.add_axes([0.35, 0.07, 0.3, 0.015])
    cb = fig.colorbar(im, cax=cx, orientation="horizontal"); cb.set_label("通るリンクの数（灰色＝3 本未満で色をつけない）", fontsize=10)
    fig.text(0.01, 0.975, "地図の上の色のつくり方：リンクの判定を、電波の通り道のマスに配り直す", fontsize=16, va="top")
    fig.text(0.01, 0.94, "マスの色＝そのマスを通るリンクのうち、その時間に「反応あり」だったものの割合。"
                         "マス＝4 目盛り（約 0.6 m）四方。だ円の太さ＝2 台までの距離の合計が 2 台の間の距離＋約 2 m 以内。",
             fontsize=10.5, va="top", color="#444444")
    save(fig, "fig_heat_how")


def main():
    J, G, W = setup()
    cov = W.sum(0)
    print(f"links {len(J['links'])}, cells {len(G['x'])}, cells with >= {MIN_LINKS} links {np.mean(cov >= MIN_LINKS):.1%}, "
          f"median links per cell {np.median(cov):.0f}")
    for f in M.FLOORS:
        m = G["floor"] == f
        print(f"  {f}F: cells {m.sum()}, covered {np.mean(cov[m] >= MIN_LINKS):.1%}")
    fig_how(J, G, W)


if __name__ == "__main__":
    main()
