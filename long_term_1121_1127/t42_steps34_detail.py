# -*- coding: utf-8 -*-
"""
Task 42: steps 3 and 4 of the map colour in detail (the ellipse and the cell value), with real numbers. RSSI sheet only.

Companion of t41 (one worked example). Everything uses the t30 cells and ellipses and the t37 judgement (weekend-daytime T):
  [A] coordinates: map units, the cell grid, the height of each floor;
  [B] the ellipse of link 11->13 (3F): semi-axes, width at the middle and at the nodes, area, excess path length of the
      example cell, and the widths of the papers' values (VRTI lambda 0.1 ft, first Fresnel zone at 920 MHz,
      detector-based RTI "Delta_t about 1.2 wavelengths");
  [C] the ellipsoid in 3-D: cells per floor for a link across floors (15->9, 4F->2F) and for a long link on one floor
      (11->13), and how many same-floor links reach the floors above and below;
  [D] the cell value at 11/24 10:38 on 3F: numerator (links that react), denominator (links with data), grey cells,
      and the detector-based RTI weights 1/A for the example cell;
  [E] the band map of the breaks: per-link reaction rates of the links through the example cell.

Output: t42_steps34_numbers.txt, fig_ex3_ellipse.png/pdf, fig_ex4_floors.png/pdf, fig_ex5_cellvalue.png/pdf
Run: python t42_steps34_detail.py
"""
import os
import numpy as np
import pandas as pd

import t29_map as M
import t30_heat as H
import t31_patterns as P
from common import save, HERE

OUT = os.path.join(HERE, "t42_steps34_numbers.txt")
UNIT_M = 0.16                     # one map unit is about 0.16 m (read off the installation map, not surveyed)
WAVE_M = 299792458 / 920e6        # wavelength at 920 MHz, 0.326 m
LINK = "11-13"                    # 3F central corridor (11) -> inside classroom 5351 (13)
LINK_X = "15-9"                   # 4F central corridor (15) -> inside classroom 5251 (9), two floors down
T_BREAK = "2026-11-24 10:38"
CELL_XY = (-114.0, 10.0)          # the example cell inside classroom 5351 (3F), as in t41
OUT_XY = (-114.0, -30.0)
LINES = []
RED, GREY, INK, QUIET = "#c2410c", "#6b7280", "#1f2937", "#4b5563"
LAM_M = H.LAMBDA * UNIT_M


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def half_width(d, lam):
    """half-width of the ellipse at the middle of the link (semi-minor axis), same units as d and lam"""
    return 0.5 * np.sqrt(2 * d * lam + lam ** 2)


def cell_index(G, xy, f):
    m = (G["floor"] == f) & (G["x"] == xy[0]) & (G["y"] == xy[1])
    assert m.sum() == 1, xy
    return int(np.where(m)[0][0])


def window_of(J, when):
    ts = pd.DatetimeIndex(J["t"])
    return int(np.argmin(np.abs((ts - pd.Timestamp(when)).values)))


def link_index(J, lk):
    return [str(x) for x in J["links"]].index(lk)


def partA(G):
    note("[A] coordinates")
    note(f"  map units: 1 unit ~ {UNIT_M} m (installation map, not surveyed); cell {H.CELL:.0f} units = {H.CELL * UNIT_M:.2f} m, "
         f"area {(H.CELL * UNIT_M) ** 2:.4f} m2; floor height {H.FLOOR_H:.0f} units = {H.FLOOR_H * UNIT_M:.2f} m")
    note(f"  cell centres x = {G['xs'][0]:.0f}, {G['xs'][1]:.0f}, ... {G['xs'][-1]:.0f}; y = {G['ys'][0]:.0f}, ... {G['ys'][-1]:.0f}; "
         f"only cells inside the building outline")
    for f in M.FLOORS:
        note(f"  {f}F: z = ({f} - 2) x {H.FLOOR_H:.0f} = {(f - 2) * H.FLOOR_H:.0f} units = {(f - 2) * H.FLOOR_H * UNIT_M:.1f} m, "
             f"cells {int((G['floor'] == f).sum())}")
    note(f"  all floors: cells {len(G['x'])}")
    for n in (11, 13, 15, 9):
        p = H.node_xyz(n)
        note(f"  node {n}: {M.NODES[n]['floor']}F, (x, y, z) = ({p[0]:.0f}, {p[1]:.0f}, {p[2]:.0f}) units")


def partB(G, W, J):
    note("[B] the ellipse of 11->13 (3F, both nodes on the same floor)")
    a, b = map(int, LINK.split("-"))
    A, B = H.node_xyz(a), H.node_xyz(b)
    d = np.linalg.norm(A - B) * UNIT_M
    lam = LAM_M
    sa = (d + lam) / 2
    sb = half_width(d, lam)
    latus = sb ** 2 / sa
    area = np.pi * sa * sb
    i = link_index(J, LINK)
    n3 = int(W[i][G["floor"] == 3].sum())
    # cells of the full ellipse on the 3F plane if the building outline did not cut it
    xs, ys = np.meshgrid(G["xs"], G["ys"])
    P3 = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, (3 - 2) * H.FLOOR_H)]
    full = int((np.linalg.norm(P3 - A, axis=1) + np.linalg.norm(P3 - B, axis=1) <= np.linalg.norm(A - B) + H.LAMBDA).sum())
    note(f"  d = {d:.2f} m, lambda = {lam:.2f} m; semi-major (d + lambda)/2 = {sa:.2f} m, focus to centre d/2 = {d / 2:.2f} m, "
         f"beyond each node (lambda/2) = {lam / 2:.2f} m")
    note(f"  semi-minor = half-width at the middle = sqrt(2 d lambda + lambda^2)/2 = {sb:.2f} m; "
         f"half-width at a node (semi-latus rectum b^2/a) = {latus:.2f} m")
    note(f"  area pi a b = {area:.1f} m2 = {area / (H.CELL * UNIT_M) ** 2:.0f} cells; cells inside on 3F: {full} on the whole grid, "
         f"{n3} inside the building ({n3 * (H.CELL * UNIT_M) ** 2:.1f} m2)")
    for name, xy in (("example", CELL_XY), ("outside", OUT_XY)):
        c = cell_index(G, xy, 3)
        Pc = np.array([G["x"][c], G["y"][c], H.FLOOR_H])
        s = (np.linalg.norm(Pc - A) + np.linalg.norm(Pc - B)) * UNIT_M
        note(f"  {name} cell: sum of distances {s:.2f} m, excess path length {s - d:.2f} m "
             f"({'<=' if s - d <= lam else '>'} lambda {lam:.2f} m)")
    rows = [("VRTI [1] Table I (lambda 0.1 ft)", 0.1 * 0.3048),
            ("first Fresnel zone at 920 MHz (half a wavelength)", WAVE_M / 2),
            ("detector-based RTI [2] 'Delta_t close to a wavelength, e.g. 1.2 c0/fc', at 920 MHz", 1.2 * WAVE_M),
            ("detector-based RTI [2] Table I 15.625 cm at 2.4425 GHz, in wavelengths -> 920 MHz",
             0.15625 / (299792458 / 2.4425e9) * WAVE_M),
            ("this map (12 units)", lam)]
    note(f"  half-width at the middle of 11->13 (d = {d:.2f} m) and of a 10 m link for each excess path length:")
    out = []
    for name, v in rows:
        note(f"    {name}: {v:.3f} m -> 11->13 +-{half_width(d, v):.2f} m, 10 m link +-{half_width(10, v):.2f} m, "
             f"{v / WAVE_M:.2f} wavelengths")
        out.append((name, v))
    return dict(d=d, sa=sa, sb=sb, latus=latus, area=area, n3=n3, full=full, rows=out)


def partC(G, W, J):
    note("[C] the ellipsoid in 3-D: cells per floor")
    res = {}
    for lk in (LINK, LINK_X, "11-16"):
        a, b = map(int, lk.split("-"))
        A, B = H.node_xyz(a), H.node_xyz(b)
        i = link_index(J, lk)
        per = {f: int(W[i][G["floor"] == f].sum()) for f in M.FLOORS}
        dh = np.linalg.norm(A[:2] - B[:2]) * UNIT_M
        dz = abs(A[2] - B[2]) * UNIT_M
        d = np.linalg.norm(A - B) * UNIT_M
        note(f"  {lk.replace('-', '->')} ({M.NODES[a]['floor']}F->{M.NODES[b]['floor']}F): horizontal {dh:.2f} m, height {dz:.2f} m, "
             f"straight 3-D {d:.2f} m, half-width at the middle +-{half_width(d, LAM_M):.2f} m; cells 2F {per[2]}, 3F {per[3]}, 4F {per[4]}")
        res[lk] = dict(per=per, d=d, dh=dh, dz=dz)
    c = cell_index(G, CELL_XY, 3)
    a, b = map(int, LINK_X.split("-"))
    A, B = H.node_xyz(a), H.node_xyz(b)
    Pc = np.array([G["x"][c], G["y"][c], H.FLOOR_H])
    da, db = np.linalg.norm(Pc - A) * UNIT_M, np.linalg.norm(Pc - B) * UNIT_M
    d = np.linalg.norm(A - B) * UNIT_M
    note(f"  example cell (3F, z = {H.FLOOR_H * UNIT_M:.1f} m) and 15->9: to 15 {da:.2f} m + to 9 {db:.2f} m = {da + db:.2f} m, "
         f"limit {d:.2f} + {LAM_M:.2f} = {d + LAM_M:.2f} m -> {'inside' if da + db <= d + LAM_M else 'outside'}")
    res["ex"] = dict(da=da, db=db, d=d)
    links = [str(x) for x in J["links"]]
    same = []
    for i, lk in enumerate(links):
        a, b = map(int, lk.split("-"))
        if M.NODES[a]["floor"] != M.NODES[b]["floor"]:
            continue
        f0 = M.NODES[a]["floor"]
        d = np.linalg.norm(H.node_xyz(a) - H.node_xyz(b)) * UNIT_M
        other = int(W[i][G["floor"] != f0].sum())
        same.append((d, other, int(W[i].sum())))
    same = np.array(same)
    reach = same[:, 1] > 0
    dcut = (4 * (H.FLOOR_H * UNIT_M) ** 2 - LAM_M ** 2) / (2 * LAM_M)
    note(f"  same-floor links {len(same)}: {reach.sum()} also pass cells on another floor (their ellipsoid is more than "
         f"{H.FLOOR_H * UNIT_M:.1f} m high at the middle when d > {dcut:.1f} m); share of their cells on other floors: median "
         f"{np.median(same[reach, 1] / same[reach, 2]):.1%}, all same-floor links together {same[:, 1].sum() / same[:, 2].sum():.1%}")
    n = W.sum(1)
    note(f"  cells per link (all floors): median {np.median(n):.0f}, min {n.min()}, max {n.max()}")
    res["same"] = dict(n=len(same), reach=int(reach.sum()), dcut=dcut)
    return res


def partD(G, W, J):
    note("[D] the cell value at 11/24 10:38 (3F)")
    k = window_of(J, T_BREAK)
    lab = J["lab"][k]
    react, valid = (lab == 2), (lab >= 0)
    Wf = W.astype(float)
    num = Wf.T @ react
    den = Wf.T @ valid
    allw = Wf.T @ np.ones(len(lab))
    h = H.heat(W, react, valid)
    c = cell_index(G, CELL_XY, 3)
    m3 = G["floor"] == 3
    note(f"  window starts {pd.Timestamp(J['t'][k]):%m/%d %H:%M:%S}; links with data {int(valid.sum())} of {len(lab)}, "
         f"reaction {int(react.sum())}, unsure {int((lab == 1).sum())}, none {int((lab == 0).sum())}, no data {int((lab < 0).sum())}")
    note(f"  example cell: links through it {int(allw[c])}, with data (denominator) {int(den[c])}, reaction (numerator) {int(num[c])}, "
         f"value {h[c]:.3f}")
    note(f"  3F: cells {int(m3.sum())}; denominator median {np.median(den[m3]):.0f} (max {int(den[m3].max())}); "
         f"grey (denominator < {H.MIN_LINKS}) {np.mean(den[m3] < H.MIN_LINKS):.1%}; of the coloured cells: <= 2 % "
         f"{np.mean(h[m3][np.isfinite(h[m3])] <= 0.02):.1%}, 2-40 % {np.mean((h[m3] > 0.02) & (h[m3] < 0.4)) / np.mean(np.isfinite(h[m3])):.1%}, "
         f">= 40 % {np.mean(h[m3][np.isfinite(h[m3])] >= 0.4):.1%}")
    li = np.where(W[:, c])[0]
    links = [str(x) for x in J["links"]]
    # detector-based RTI weights: S = (1/A_l) / sum over ALL links whose ellipse holds the cell; links out of use drop out of
    # the sum Pi = W I xi but not of the normalisation
    d = np.array([np.linalg.norm(H.node_xyz(int(links[j].split('-')[0])) - H.node_xyz(int(links[j].split('-')[1])))
                  for j in li]) * UNIT_M
    A_eq2 = np.pi / 4 * (d + LAM_M) * np.sqrt(2 * d * LAM_M + LAM_M ** 2)
    A_cells = W[li].sum(1).astype(float)
    ok = valid[li]
    r = react[li]
    out = dict(k=k, num=num, den=den, h=h, c=c, li=li, d=d, A_eq2=A_eq2, A_cells=A_cells)
    for name, A in (("area by eq. (2) of [2]", A_eq2), ("area = cells passed (as t40)", A_cells)):
        S = (1 / A) / (1 / A).sum()
        pi_paper = float((S * ok * r).sum())
        S2 = np.where(ok, 1 / A, 0) / (1 / A[ok]).sum()
        pi_ours = float((S2 * r).sum())
        note(f"  weights 1/A, {name}: [2] as written (no-data links stay in the normalisation) {pi_paper:.3f}; "
             f"no-data links left out of both {pi_ours:.3f}")
        out[name] = (pi_paper, pi_ours)
    eq_paper = float((ok * r).sum() / len(li))
    note(f"  equal weights: [2] as written {int((ok * r).sum())} / {len(li)} = {eq_paper:.3f}; this map {int(num[c])} / {int(den[c])} = {h[c]:.3f}")
    note("  links through the example cell (length, area A by eq. 2, cells passed, decision):")
    for j, dj, Aj, nc in zip(li, d, A_eq2, A_cells):
        note(f"    {links[j].replace('-', '->'):7s} {dj:5.1f} m  A {Aj:6.1f} m2  cells {int(nc):5d}  "
             f"{({2: 'reaction', 1: 'unsure', 0: 'none', -1: 'no data'})[int(lab[j])]}")
    out["eq_paper"] = eq_paper
    return out


def partE(G, W, J):
    note("[E] the band map of the breaks: per-link reaction rates of the links through the example cell")
    c = cell_index(G, CELL_XY, 3)
    m = P.mask_of(J, "breaks", H.CLS)
    r, val = H.band_rates(J, m)
    li = np.where(W[:, c])[0]
    links = [str(x) for x in J["links"]]
    n = (J["lab"][m][:, li] >= 0).sum(0)
    rows = []
    for j, nj in zip(li, n):
        note(f"    {links[j].replace('-', '->'):7s} windows with data {int(nj):3d}  reaction rate {r[j]:.3f}")
        rows.append((links[j], int(nj), r[j]))
    hb = H.heat(W, r, val)
    note(f"  windows in the band {int(m.sum())}; cell value = mean of the {int(val[li].sum())} rates = {np.nanmean(r[li][val[li]]):.4f} "
         f"(t30 {hb[c]:.4f})")
    assert abs(np.nanmean(r[li][val[li]]) - hb[c]) < 1e-6
    return dict(rows=rows, hb=hb[c], nwin=int(m.sum()))


SERIES = [  # excess path lengths compared in fig_ex3 (reference categorical palette, slots 1-4, validated)
    ("この地図 λ＝1.92 m", LAM_M, "#257de0", "-"),
    ("[2] の目安 1.2 波長＝0.39 m", 1.2 * WAVE_M, "#f47230", "--"),
    ("第 1 フレネルゾーン 半波長＝0.16 m", WAVE_M / 2, "#00b894", "-."),
    ("[1] の値 0.1 ft＝0.03 m", 0.1 * 0.3048, "#f2a600", ":"),
]


def plan_ax(fig, rect, floor, px, py, title=None, fs=12):
    ax = fig.add_axes(rect)
    M.draw_plan(ax, floor, names=False, mute=True, fs=6)
    ax.set_xlim(*px); ax.set_ylim(*py); ax.set_aspect("equal"); ax.axis("off")
    ax.text(px[0] + 2, py[1] + 4, f"{floor}F", fontsize=12, va="top", color=INK, zorder=30)
    if title:
        ax.set_title(title, fontsize=fs, loc="left", color=INK)
    return ax


def cells_img(ax, G, w, floor, color, alpha=0.45):
    from matplotlib.colors import ListedColormap
    v = np.where(w, 1.0, np.nan)
    ax.imshow(H.to_image(G, v, floor), extent=H.extent(G), cmap=ListedColormap([color]), alpha=alpha, zorder=6,
              interpolation="nearest")


def ellipse_xy(A, B, ex_units, n=361):
    """outline of the ellipse with foci A, B (x, y in map units) and excess path length ex_units"""
    d = np.linalg.norm(B - A)
    u = (B - A) / d
    v = np.array([-u[1], u[0]])
    a = (d + ex_units) / 2
    b = half_width(d, ex_units)
    t = np.linspace(0, 2 * np.pi, n)
    C = (A + B) / 2
    return C[:, None] + a * np.cos(t) * u[:, None] + b * np.sin(t) * v[:, None]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9ca3af")
    ax.tick_params(colors=QUIET, labelsize=9.5)
    ax.grid(color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def fig3(G, W, J, rb):
    """step 3: the ellipse of 11->13 on 3F and its width for the excess path lengths of the papers"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    M._font()
    a, b = map(int, LINK.split("-"))
    A, B = H.node_xyz(a)[:2], H.node_xyz(b)[:2]
    fig = plt.figure(figsize=(16, 6.6))
    px, py = (-232, 62), (78, -96)
    ax = plan_ax(fig, [0.005, 0.13, 0.56, 0.7], 3, px, py, "① リンク 11→13 のだ円（3F）と、論文の値でのだ円")
    cells_img(ax, G, W[link_index(J, LINK)] & (G["floor"] == 3), 3, "#84b9f3", 0.5)
    for name, ex, col, ls in SERIES[::-1]:
        xy = ellipse_xy(A, B, ex / UNIT_M)
        ax.plot(xy[0], xy[1], color=col, lw=2.2 if ex == LAM_M else 1.8, ls=ls, zorder=12)
    ax.plot([A[0], B[0]], [A[1], B[1]], color=INK, lw=1.0, zorder=11)
    for n, p in ((a, A), (b, B)):
        ax.plot(*p, marker="o", ms=17, mfc="white", mec=INK, mew=1.3, zorder=20)
        ax.text(*p, str(n), ha="center", va="center", fontsize=9, zorder=21, color=INK)
    d = np.linalg.norm(B - A)
    u = (B - A) / d
    v = np.array([-u[1], u[0]])
    C = (A + B) / 2
    sb, lat, lam = rb["sb"] / UNIT_M, rb["latus"] / UNIT_M, H.LAMBDA
    kw = dict(arrowstyle="<->", color=INK, lw=1.1, shrinkA=0, shrinkB=0)
    tk = dict(fontsize=10, color=INK, zorder=26, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    lead = dict(arrowstyle="-", color=GREY, lw=0.8, shrinkA=2, shrinkB=2)
    ax.annotate("", xy=C - sb * v, xytext=C, arrowprops=kw, zorder=25)
    ax.annotate(f"b＝{rb['sb']:.2f} m（真ん中の半分の幅）", xy=C - 0.6 * sb * v, xytext=C - 0.6 * sb * v - 16 * u,
                ha="left", va="center", arrowprops=lead, **tk)
    ax.annotate("", xy=B + lat * v, xytext=B, arrowprops=kw, zorder=25)
    ax.annotate(f"{rb['latus']:.2f} m（ノードの位置での半分の幅）", xy=B + 0.6 * lat * v, xytext=B + 26 * v + 4 * u,
                ha="right", va="bottom", arrowprops=lead, **tk)
    ax.annotate("", xy=B + lam / 2 * u, xytext=B, arrowprops=kw, zorder=25)
    ax.annotate(f"λ/2＝{LAM_M / 2:.2f} m（ノードの外側）", xy=B + lam / 4 * u, xytext=B + 8 * u - 24 * v,
                ha="right", va="top", arrowprops=lead, **tk)
    c = cell_index(G, CELL_XY, 3)
    o = cell_index(G, OUT_XY, 3)
    ax.plot(G["x"][c], G["y"][c], marker="*", ms=19, color=RED, mec="white", mew=1.2, zorder=22)
    ax.plot(G["x"][o], G["y"][o], marker="X", ms=12, color=GREY, mec="white", mew=1.2, zorder=22)
    hd = [Line2D([0], [0], color=col, lw=2, ls=ls) for _, _, col, ls in SERIES]
    hd.append(Line2D([0], [0], marker="s", color="none", mfc="#84b9f3", mec="none", ms=10, alpha=0.7))
    ax.legend(hd, [s[0] for s in SERIES] + [f"この地図で 11→13 が通るマス（3F、{rb['n3']} マス）"], loc="upper left",
              bbox_to_anchor=(0.0, -0.01), ncol=3, fontsize=9.5, frameon=False, handlelength=2.6)
    ax2 = fig.add_axes([0.64, 0.2, 0.34, 0.6])
    style(ax2)
    dd = np.linspace(0, 70, 300)
    for name, ex, col, ls in SERIES:
        ax2.plot(dd, half_width(dd, ex), color=col, lw=2, ls=ls)
        ax2.text(70.8, half_width(70, ex), name.split("＝")[0].replace("この地図 λ", "この地図"), color=INK, fontsize=9, va="center")
    links = [str(x) for x in J["links"]]
    L = np.array([np.linalg.norm(H.node_xyz(int(k.split('-')[0])) - H.node_xyz(int(k.split('-')[1]))) for k in links]) * UNIT_M
    ax2.plot(L, np.full(len(L), -0.25), "|", color=GREY, ms=9, mew=1.0, clip_on=False)
    ax2.axhline(H.FLOOR_H * UNIT_M, color=GREY, lw=1, ls=(0, (4, 3)))
    ax2.text(1, H.FLOOR_H * UNIT_M + 0.12, "階の高さ 4 m", fontsize=9, color=QUIET, va="bottom")
    ax2.plot([rb["d"]], [rb["sb"]], "o", color="#257de0", ms=8, mec="white", mew=1.2, zorder=5)
    ax2.annotate(f"11→13（{rb['d']:.1f} m）：±{rb['sb']:.2f} m", (rb["d"], rb["sb"]), (rb["d"] + 5, rb["sb"] - 0.75),
                 fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax2.set_xlim(0, 70); ax2.set_ylim(-0.5, 9)
    ax2.set_xlabel("リンクの長さ d（m）　下の縦線＝165 本のリンクの長さ", fontsize=10.5, color=INK)
    ax2.set_ylabel("真ん中での半分の幅 b（m）", fontsize=10.5, color=INK)
    ax2.set_title("② だ円の太さ：b＝√(2dλ＋λ²)／2", fontsize=12, loc="left", color=INK)
    fig.text(0.01, 0.985, "手順 3 のくわしい図：だ円の形と大きさ", fontsize=15, color=INK, va="top")
    fig.text(0.01, 0.925, "だ円＝2 台のノードを焦点とし、2 台までの距離の和が「2 台の間の距離 d ＋ λ」以下の範囲。"
                          "λ は「まっすぐの道より長くなる分（余分な経路長）」の上限。★ は例のマス（余分な経路長 0.63 m）、× は外のマス（5.79 m）。",
             fontsize=10.5, color=QUIET, va="top")
    save(fig, "fig_ex3_ellipse")


def side_view(ax, lk, title):
    """intersection of the link's ellipsoid with the vertical plane through the link; floors as horizontal lines"""
    a, b = map(int, lk.split("-"))
    A, B = H.node_xyz(a) * UNIT_M, H.node_xyz(b) * UNIT_M
    u = (B[:2] - A[:2]) / np.linalg.norm(B[:2] - A[:2])
    Dh = np.linalg.norm(B[:2] - A[:2])
    d = np.linalg.norm(B - A)
    s = np.linspace(-4, Dh + 4, 500)
    z = np.linspace(-7, 15, 400)
    S, Z = np.meshgrid(s, z)
    X = A[0] + S * u[0]; Y = A[1] + S * u[1]
    inside = (np.sqrt((X - A[0]) ** 2 + (Y - A[1]) ** 2 + (Z - A[2]) ** 2)
              + np.sqrt((X - B[0]) ** 2 + (Y - B[1]) ** 2 + (Z - B[2]) ** 2)) <= d + LAM_M
    ax.contourf(S, Z, inside.astype(float), levels=[0.5, 1.5], colors=["#cce3fd"])
    ax.contour(S, Z, inside.astype(float), levels=[0.5], colors=["#257de0"], linewidths=1.6)
    for f in M.FLOORS:
        zf = (f - 2) * H.FLOOR_H * UNIT_M
        ax.axhline(zf, color="#9ca3af", lw=1.0)
        m = inside[np.argmin(np.abs(z - zf))]
        if m.any():
            ax.plot([s[m].min(), s[m].max()], [zf, zf], color="#1757ac", lw=3.2, solid_capstyle="butt")
        ax.text(s[0] - 0.6 if u[0] > 0 else s[-1] + 0.6, zf, f"{f}F", ha="right", va="center", fontsize=10, color=INK)
    ax.plot([0, Dh], [A[2], B[2]], color=INK, lw=1.0)
    for n, p, sp in ((a, A, 0), (b, B, Dh)):
        ax.plot(sp, p[2], marker="o", ms=15, mfc="white", mec=INK, mew=1.2, zorder=5)
        ax.text(sp, p[2], str(n), ha="center", va="center", fontsize=8.5, zorder=6)
    ax.set_xlim(s[0] - 3.5, s[-1]); ax.set_ylim(-6.5, 14)
    if u[0] < 0:                       # the link runs to the west: put west on the left, as in the plans
        ax.set_xlim(s[-1] + 3.5, s[0])
    ax.set_aspect("equal")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(labelsize=9, colors=QUIET)
    ax.set_xlabel(f"{a} からの水平の距離（m）", fontsize=9.5, color=INK)
    ax.set_title(title, fontsize=11, loc="left", color=INK)


def fig4(G, W, J, rc):
    """step 3-3: the ellipsoid cuts each floor (a link across two floors, and a long link on one floor)"""
    import matplotlib.pyplot as plt
    M._font()
    fig = plt.figure(figsize=(16, 8.2))
    px, py = (-236, 46), (78, -96)
    rows = [(LINK_X, 0.47, "15→9：4F の中央の廊下 → 2F の教室 5251 の中（2 階下）"),
            (LINK, 0.03, "11→13：どちらも 3F（同じ階のリンク）")]
    c = cell_index(G, CELL_XY, 3)
    for lk, y0, title in rows:
        a, b = map(int, lk.split("-"))
        i = link_index(J, lk)
        fig.text(0.01, y0 + 0.37, title, fontsize=13, color=INK, va="bottom")
        side_view(fig.add_axes([0.03, y0 + 0.04, 0.24, 0.27]), lk, "横から見た図（リンクを通る縦の面）")
        for k, f in enumerate((4, 3, 2)):
            n = rc[lk]["per"][f]
            ax = plan_ax(fig, [0.29 + k * 0.237, y0 + 0.01, 0.232, 0.32], f, px, py, f"上から見た {f}F：{n} マス", fs=11)
            cells_img(ax, G, W[i] & (G["floor"] == f), f, "#257de0", 0.42)
            for nd in (a, b):
                p = M.NODES[nd]
                same = p["floor"] == f
                ax.plot(p["x"], p["y"], marker="o", ms=14, mfc="white" if same else "none", mec=INK,
                        mew=1.2, ls="none", zorder=20, alpha=1 if same else 0.75)
                ax.text(p["x"], p["y"] + (0 if same else 13), str(nd) if same else f"{nd}（{p['floor']}F）", ha="center",
                        va="center", fontsize=8.5 if same else 8, color=INK, zorder=21)
            if f == 3:
                ax.plot(G["x"][c], G["y"][c], marker="*", ms=16, color=RED, mec="white", mew=1.1, zorder=22)
    fig.text(0.01, 0.995, "手順 3 のくわしい図：階をまたぐリンク（だ円体）", fontsize=15, color=INK, va="top")
    fig.text(0.01, 0.958, "マスの位置は 3 次元（2F の床を高さ 0 m、3F を 4 m、4F を 8 m）。だ円体を各階の高さで切った断面が、その階で通るマス。"
                          "同じ階のリンクでも、真ん中の半分の幅が 4 m を超えると上下の階のマスも通る。★ は例のマス。",
             fontsize=10.5, color=QUIET, va="top")
    save(fig, "fig_ex4_floors")


def fig5(G, W, J, rd):
    """step 4: numerator, denominator and their ratio on 3F at 11/24 10:38"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    M._font()
    fig = plt.figure(figsize=(13.5, 13))
    px, py = (-336, 286), (76, -114)
    m3 = G["floor"] == 3
    c = rd["c"]
    grey = np.where(rd["den"] < H.MIN_LINKS, 1.0, np.nan)
    specs = [("num", "① 分子：そのマスを通り、反応ありのリンクの本数", "Oranges", f"{int(rd['num'][c])} 本"),
             ("den", f"② 分母：そのマスを通り、データのあるリンクの本数（{H.MIN_LINKS} 本未満は灰色）", "Blues", f"{int(rd['den'][c])} 本"),
             ("h", "③ マスの値 ＝ ① ÷ ②", None, f"{rd['h'][c]:.0%}")]
    for k, (key, title, cmap, lab) in enumerate(specs):
        y0 = 0.66 - k * 0.315
        ax = plan_ax(fig, [0.01, y0, 0.84, 0.27], 3, px, py, title, fs=12.5)
        if key == "h":
            im = H.draw_heat(ax, G, rd["h"], 3)
        else:
            v = np.where(rd["den"] >= H.MIN_LINKS, rd[key], np.nan)
            vmax = float(np.nanmax(np.where(m3, rd[key], np.nan)))
            im = ax.imshow(H.to_image(G, v, 3), extent=H.extent(G), cmap=cmap, vmin=0, vmax=vmax, alpha=0.85, zorder=6,
                           interpolation="nearest")
            ax.imshow(H.to_image(G, grey, 3), extent=H.extent(G), cmap=ListedColormap([H.UNKNOWN_COLOR]), alpha=0.9,
                      zorder=6, interpolation="nearest")
        M.draw_nodes_plan(ax, 3, size=150, fs=7.5)
        ax.plot(G["x"][c], G["y"][c], marker="*", ms=17, color="white" if key == "h" else RED, mec=INK, mew=1.0, zorder=22)
        ax.text(G["x"][c] + 7, G["y"][c] - 3, lab, fontsize=11, color=INK, zorder=26, va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        cax = fig.add_axes([0.87, y0 + 0.04, 0.015, 0.19])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=9)
        if key == "h":
            cb.set_ticks([0.02, 0.1, 0.2, 0.3, 0.4]); cb.set_ticklabels(["2 %", "10 %", "20 %", "30 %", "40 % 以上"])
        else:
            cb.set_label("本", fontsize=9.5, rotation=0, labelpad=10)
    fig.text(0.01, 0.995, "手順 4 のくわしい図：11/24 10:38 の窓の 3F（休み時間）", fontsize=15, color=INK, va="top")
    fig.text(0.01, 0.968, "どのマスでも同じ計算をする。★ の例のマスは ① 9 本 ÷ ② 15 本 ＝ 60 %。"
                          "「分からない」のリンクは ① に入れず ② に入れる。データのないリンクはどちらにも入れない。",
             fontsize=10.5, color=QUIET, va="top")
    H.key(fig, 0.02, 0.025, fs=10, row=True, short=True, dx=0.17)
    save(fig, "fig_ex5_cellvalue")


def main():
    J, G, W = H.setup()
    partA(G)
    rb = partB(G, W, J)
    rc = partC(G, W, J)
    rd = partD(G, W, J)
    re_ = partE(G, W, J)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")
    fig3(G, W, J, rb)
    fig4(G, W, J, rc)
    fig5(G, W, J, rd)
    return J, G, W, rb, rc, rd, re_


if __name__ == "__main__":
    main()
