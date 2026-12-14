# -*- coding: utf-8 -*-
"""
Task 43: what a map cell is (for the docs). RSSI sheet only.

  [A] the cells of the real map: size, count, and how alike neighbouring cells are - the links through the example cell
      of t41/t42 (3F, inside classroom 5351) compared with the links through the cells around it, how many 3F cells have
      exactly the same set of links, and how many 3F cells share its value at 11/24 10:38;
  [B] the directions of the links: share of links that run along the east-west corridor;
  [C] a made-up example (not data): one person in a 20 m x 12 m room with 8 nodes on the walls (28 links); a link reacts
      when the person is inside its ellipse (lambda 1.92 m, as the map); cell value = reacting / passing, as t30.
      Shows that the cells around the person get the highest value, and how wide that high area is.

Output: t43_cells_numbers.txt, fig_ex6_cells.png/pdf
Run: python t43_cells_concept.py
"""
import itertools
import os

import numpy as np

import t29_map as M
import t30_heat as H
import t42_steps34_detail as D
from common import save, HERE

OUT = os.path.join(HERE, "t43_cells_numbers.txt")
LINES = []
CS = H.CELL * D.UNIT_M                      # cell side in metres (0.64 m)
ROOM = (20.0, 12.0)                          # made-up room, metres
NODES_EX = np.array([(0, 0), (10, 0), (20, 0), (20, 12), (10, 12), (0, 12), (0, 6), (20, 6)], float)
PERSON = np.array([CS * 10.5, CS * 6.5])     # the centre of a cell: (6.72 m, 4.16 m)
ORANGE, LINEGREY, BLUE = "#f47230", "#b8bec7", "#257de0"


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def partA(G, W, J):
    note("[A] the cells of the real map")
    m3 = G["floor"] == 3
    note(f"  cell side {H.CELL:.0f} map units = {CS:.2f} m, area {CS * CS:.2f} m2; cells per floor {int(m3.sum())}, "
         f"all floors {len(G['x'])}; only cells inside the building outline")
    c = D.cell_index(G, D.CELL_XY, 3)
    sc = W[:, c]
    note(f"  example cell 3F {D.CELL_XY}: links through it {int(sc.sum())}")
    res = []
    for dx, dy in [(-4, 0), (4, 0), (0, -4), (0, 4), (-4, -4), (4, 4), (-4, 4), (4, -4)]:
        xy = (D.CELL_XY[0] + dx, D.CELL_XY[1] + dy)
        m = m3 & (G["x"] == xy[0]) & (G["y"] == xy[1])
        if m.sum() != 1:
            continue
        s2 = W[:, int(np.where(m)[0][0])]
        same = int((sc & s2).sum())
        res.append((xy, int(s2.sum()), same, int((sc ^ s2).sum())))
    for xy, n2, same, diff in res:
        note(f"    neighbour {xy}: links {n2}, shared with the example cell {same}, different {diff}")
    nsame = int(sum(r[3] == 0 for r in res))
    note(f"  neighbours with exactly the same links: {nsame} of {len(res)}")
    eq = m3 & np.all(W == sc[:, None], axis=0)
    note(f"  3F cells with exactly the same set of links as the example cell: {int(eq.sum())} "
         f"({eq.sum() * CS * CS:.1f} m2); x {G['x'][eq].min():.0f}..{G['x'][eq].max():.0f}, "
         f"y {G['y'][eq].min():.0f}..{G['y'][eq].max():.0f} map units")
    k = D.window_of(J, D.T_BREAK)
    lab = J["lab"][k]
    h = H.heat(W, lab == 2, lab >= 0)
    same_v = m3 & np.isfinite(h) & (np.abs(h - h[c]) < 1e-6)
    note(f"  at 11/24 10:38 the example cell has {h[c]:.3f}; 3F cells with the same value {int(same_v.sum())} "
         f"({same_v.sum() * CS * CS:.1f} m2)")
    nb = [h[m3 & (G["x"] == xy[0]) & (G["y"] == xy[1])][0] for xy, *_ in res]
    note(f"  at 10:38 the 8 neighbours of the example cell have {min(nb):.3f} .. {max(nb):.3f}")
    img = H.to_image(G, h, 3)
    dd = np.concatenate([np.abs(img[:, 1:] - img[:, :-1]).ravel(), np.abs(img[1:, :] - img[:-1, :]).ravel()])
    dd = dd[np.isfinite(dd)]
    note(f"  at 10:38 on 3F, pairs of side-by-side coloured cells {len(dd)}: exactly the same value {np.mean(dd < 1e-6):.0%}, "
         f"differ by 5 points or less {np.mean(dd <= 0.05 + 1e-6):.0%}, 90th percentile of the difference {np.percentile(dd, 90):.3f}")
    return dict(c=c, eq=eq)


def partB(J):
    note("[B] directions of the links (horizontal plane)")
    ang, flat = [], 0
    for lk in J["links"]:
        a, b = map(int, str(lk).split("-"))
        A, B = H.node_xyz(a), H.node_xyz(b)
        dx, dy = B[0] - A[0], B[1] - A[1]
        if np.hypot(dx, dy) * D.UNIT_M < 2.0:
            flat += 1
            continue
        ang.append(np.degrees(np.arctan2(dy, dx)) % 180)
    ang = np.array(ang)
    ew = np.minimum(ang, 180 - ang) <= 20
    note(f"  links {len(J['links'])}; nearly straight up or down (horizontal distance < 2 m) {flat}; of the other "
         f"{len(ang)}, within 20 degrees of east-west (the corridor) {int(ew.sum())} ({ew.mean():.0%})")


def example():
    xs = np.arange(CS / 2, ROOM[0], CS)
    ys = np.arange(CS / 2, ROOM[1], CS)
    GX, GY = np.meshgrid(xs, ys)
    P = np.c_[GX.ravel(), GY.ravel()]
    L = list(itertools.combinations(range(len(NODES_EX)), 2))

    def inside(Q, a, b):
        A, B = NODES_EX[a], NODES_EX[b]
        return np.linalg.norm(Q - A, axis=-1) + np.linalg.norm(Q - B, axis=-1) <= np.linalg.norm(A - B) + D.LAM_M

    Wm = np.array([inside(P, a, b) for a, b in L])
    r = np.array([bool(inside(PERSON, a, b)) for a, b in L])
    h = H.heat(Wm, r.astype(float), np.ones(len(L), bool))
    return dict(xs=xs, ys=ys, P=P, L=L, W=Wm, r=r, h=h, shape=GX.shape)


def partC(E):
    note("[C] made-up example (not data): one person, 8 nodes on the walls of a 20 m x 12 m room")
    h, P = E["h"], E["P"]
    note(f"  links {len(E['L'])}; the person at ({PERSON[0]:.2f}, {PERSON[1]:.2f}) m is inside the ellipse of "
         f"{int(E['r'].sum())} links (these react)")
    pc = int(np.argmin(np.linalg.norm(P - PERSON, axis=1)))
    den = E["W"].sum(0)
    note(f"  cells {len(P)}; links through a cell: median {np.median(den):.0f} (min {den.min()}, max {den.max()}); "
         f"grey (< {H.MIN_LINKS}) {int((den < H.MIN_LINKS).sum())}")
    note(f"  the person's cell: {int(E['W'][:, pc].astype(int) @ E['r'])} / {int(den[pc])} = {h[pc]:.3f}")
    out = {}
    for t in (1.0, 0.8, 0.6):
        m = h >= t - 1e-9
        dist = np.linalg.norm(P[m] - PERSON, axis=1)
        note(f"  cells with value >= {t:.0%}: {int(m.sum())} ({m.sum() * CS * CS:.1f} m2); distance from the person "
             f"up to {dist.max():.1f} m")
        out[t] = (int(m.sum()), m.sum() * CS * CS, dist.max())
    return out


def fig6(G, W, J, ra, E, rc):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    M._font()
    fig = plt.figure(figsize=(17, 5.6))
    INK, QUIET = D.INK, D.QUIET

    # (1) the real map, zoomed in around classroom 5351 (3F)
    px, py = (-166, -54), (48, -15)
    ax = D.plan_ax(fig, [0.01, 0.03, 0.34, 0.74], 3, px, py)
    ax.set_anchor("N")
    j = D.link_index(J, D.LINK)
    m3 = (G["floor"] == 3) & (G["x"] > px[0] - 4) & (G["x"] < px[1] + 4) & (G["y"] > py[1] - 4) & (G["y"] < py[0] + 4)
    rin, rout = [], []
    for i in np.where(m3)[0]:
        R = Rectangle((G["x"][i] - H.CELL / 2, G["y"][i] - H.CELL / 2), H.CELL, H.CELL)
        (rin if W[j, i] else rout).append(R)
    ax.add_collection(PatchCollection(rout, facecolor="none", edgecolor="#c3c8d0", lw=0.5, zorder=7))
    ax.add_collection(PatchCollection(rin, facecolor=BLUE, alpha=0.28, edgecolor="#8fb5e6", lw=0.5, zorder=7))
    A = H.node_xyz(11)[:2]; B = H.node_xyz(13)[:2]
    e = D.ellipse_xy(A, B, H.LAMBDA)
    ax.plot(e[0], e[1], color=BLUE, lw=2.0, zorder=9)
    for n, dn in M.NODES.items():          # only the nodes inside this zoom; clip the labels to the panel
        if dn["floor"] == 3 and px[0] <= dn["x"] <= px[1] and py[1] <= dn["y"] <= py[0]:
            ax.scatter([dn["x"]], [dn["y"]], s=230, color="white", edgecolor="#1c1c1c", lw=1.3, zorder=20)
            ax.text(dn["x"], dn["y"], str(n), ha="center", va="center", fontsize=9, zorder=21, clip_on=True)
    cx, cy = G["x"][ra["c"]], G["y"][ra["c"]]
    ax.add_patch(Rectangle((cx - H.CELL / 2, cy - H.CELL / 2), H.CELL, H.CELL, fc="none", ec=D.RED, lw=2.4, zorder=21))
    ax.annotate("★ の 1 マス（一辺 0.64 m）", xy=(cx + 2, cy + 2), xytext=(cx + 12, cy + 22), fontsize=10.5, color=INK,
                zorder=30, arrowprops=dict(arrowstyle="-", color=INK, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))
    line_y = lambda x: B[1] + (x - B[0]) * (A[1] - B[1]) / (A[0] - B[0])
    side = (e[1] < line_y(e[0])) & (e[0] > -80) & (e[0] < -70)
    bx, by = e[0][side][0], e[1][side][0]
    ax.annotate("リンク 11→13 のだ円（青いマス＝このリンクが通るマス）", xy=(bx, by), xytext=(-150, -11), fontsize=10,
                color=INK, zorder=30, arrowprops=dict(arrowstyle="-", color=INK, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))
    ax.text(-154, 2, "教室 5351", fontsize=10.5, color=INK, zorder=30,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95))
    sb = 5 / D.UNIT_M
    ax.plot([-146, -146 + sb], [45.5] * 2, color=INK, lw=2, zorder=30)
    ax.text(-146 + sb + 2, 45.5, "5 m", ha="left", va="center", fontsize=10, color=INK, zorder=30)
    ax.set_title("① 実際の地図（3F の一部を拡大）：マス＝床を方眼紙のように区切った正方形", fontsize=12, loc="left", color=INK)

    # (2) made-up example: the links
    ext = [0, ROOM[0], ROOM[1], 0]
    ax2 = fig.add_axes([0.37, 0.03, 0.29, 0.74])
    ax3 = fig.add_axes([0.685, 0.03, 0.29, 0.74])
    for a_ in (ax2, ax3):
        a_.set_xlim(-1.2, ROOM[0] + 1.2); a_.set_ylim(ROOM[1] + 1.2, -1.2); a_.set_aspect("equal"); a_.axis("off")
        a_.set_anchor("N")
        a_.add_patch(Rectangle((0, 0), ROOM[0], ROOM[1], fc="none", ec="#6b7280", lw=1.4, zorder=3))
    grid = [Rectangle((x - CS / 2, y - CS / 2), CS, CS) for x in E["xs"] for y in E["ys"]]
    ax2.add_collection(PatchCollection(grid, facecolor="none", edgecolor="#e1e4e8", lw=0.4, zorder=2))
    for (a, b), rr in sorted(zip(E["L"], E["r"]), key=lambda t: t[1]):
        A_, B_ = NODES_EX[a], NODES_EX[b]
        ax2.plot([A_[0], B_[0]], [A_[1], B_[1]], color=ORANGE if rr else LINEGREY, lw=2.2 if rr else 0.9,
                 zorder=6 if rr else 5)
    for i, (x, y) in enumerate(NODES_EX):
        ax2.scatter([x], [y], s=200, color="white", edgecolor="#1c1c1c", lw=1.3, zorder=10)
        ax2.text(x, y, "ABCDEFGH"[i], ha="center", va="center", fontsize=8.5, zorder=11)
    ax2.scatter([PERSON[0]], [PERSON[1]], s=110, color=INK, zorder=12)
    ax2.text(PERSON[0] - 1.5, PERSON[1] - 0.5, "人", fontsize=11, color=INK, zorder=12)
    ax2.set_title(f"② 作った例（データではない）：人がいると、そのまわりを通る\nリンクが反応する"
                  f"（橙 {int(E['r'].sum())} 本が反応、灰 {len(E['L']) - int(E['r'].sum())} 本は反応なし）",
                  fontsize=12, loc="left", color=INK)

    # (3) made-up example: the cell values
    img = E["h"].reshape(E["shape"])
    im = ax3.imshow(img, extent=[0, ROOM[0], ROOM[1], 0], cmap="Oranges", vmin=0, vmax=1, interpolation="nearest", zorder=1)
    ax3.contour(E["xs"], E["ys"], img, levels=[0.8 - 1e-9], colors=[INK], linewidths=1.2, zorder=4)
    for i, (x, y) in enumerate(NODES_EX):
        ax3.scatter([x], [y], s=200, color="white", edgecolor="#1c1c1c", lw=1.3, zorder=10)
        ax3.text(x, y, "ABCDEFGH"[i], ha="center", va="center", fontsize=8.5, zorder=11)
    ax3.scatter([PERSON[0]], [PERSON[1]], s=110, color="white", edgecolor=INK, lw=1.5, zorder=12)
    n80, a80, d80 = rc[0.8]
    ax3.annotate(f"黒い線の内側：値が 80 % 以上\n（{a80:.0f} m²、人から最大 {d80:.1f} m）", xy=(PERSON[0] + 5.2, PERSON[1] + 1.0),
                 xytext=(10.8, 9.6), fontsize=10, color=INK, zorder=30, arrowprops=dict(arrowstyle="-", color=INK, lw=0.9),
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    ax3.set_title("③ マスの値＝そのマスを通るリンクのうち反応した割合\n（人のまわりがいちばん高いが、広くぼやける）",
                  fontsize=12, loc="left", color=INK)
    cax = fig.add_axes([0.982, 0.3, 0.008, 0.45])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); cb.set_ticklabels(["0 %", "20 %", "40 %", "60 %", "80 %", "100 %"])
    cb.ax.tick_params(labelsize=9)
    fig.text(0.01, 0.985, "マスとは何か", fontsize=15, color=INK, va="top")
    fig.text(0.01, 0.935, "マスの場所で何かを測るのではない。そのマスのそばを通るリンクの判定から値を計算する。"
                          "②③ は作った例で、色の目盛りは実際の地図（40 % で頭打ち）とちがう。だ円の太さ λ・マスの大きさは実際の地図と同じ。",
             fontsize=10.5, color=QUIET, va="top")
    save(fig, "fig_ex6_cells")


def main():
    J, G, W = H.setup()
    ra = partA(G, W, J)
    partB(J)
    E = example()
    rc = partC(E)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")
    fig6(G, W, J, ra, E, rc)


if __name__ == "__main__":
    main()
