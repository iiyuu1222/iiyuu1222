"""
t101: the pages of t100 (which links count as over each room, per week and per period) with the building seen from the
side: the three floors stacked, seen obliquely (the 3-D drawing of t44/t48), instead of the plan seen from above, so
that the links between floors can be followed. Top: one 3-D picture per week (the room in yellow; red = node pairs
counted that week in both directions, orange = one direction only, grey dashed = counted only in another week).
Bottom: the same link x period table as t100.

Output fig_room_links_side_<room> (.png/.pdf), fig_room_links_side_all.pdf (all 12 rooms, one page each)
"""
import os

import numpy as np

import three_weeks as W
import t29_map as M
import t44_video_lines3d as L4            # noqa: F401  (sets the floor distance of the 3-D drawing, as t48)
import t47_room_links_check as T47
import t100_room_links_weeks as T100
from common import save


def side(ax, f, room, sid, now, other, title):
    import matplotlib.patches as mp
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=6, mute=True, nodes=False, floor_labels=True, floor_fs=15, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    r = T47.shape(sid)
    u, v = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
    ax.add_patch(mp.Polygon(np.c_[u, v], closed=True, facecolor="#ffd54a", edgecolor="#a16207", lw=2.0, alpha=0.9, zorder=9))
    pairs = {}
    for l in now:
        a, b = map(int, l.split("-"))
        pairs.setdefault((min(a, b), max(a, b)), set()).add(l)
    ghost = {(min(*map(int, l.split("-"))), max(*map(int, l.split("-")))) for l in other} - set(pairs)
    for (a, b) in sorted(ghost):
        pth, _ = L4.path(a, b)
        ax.plot(pth[:, 0], pth[:, 1], color="#9ca3af", ls=(0, (3, 2)), lw=1.2, zorder=12)
    for (a, b), d in sorted(pairs.items()):
        pth, _ = L4.path(a, b)
        both = len(d) == 2
        ax.plot(pth[:, 0], pth[:, 1], color="#b91c1c" if both else "#ea8c2e", lw=2.2 if both else 1.8, zorder=14,
                solid_capstyle="round", alpha=0.9)
    M.draw_nodes_3d(ax, size=150, fs=7.5, zorder=30)
    u_lo, u_hi = -262, 312
    v_lo = M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10
    v_hi = M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(v_lo, v_hi)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")


def main():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    M._font()
    R, B, rooms = T100.build()
    with PdfPages(os.path.join(W.HERE, "fig_room_links_side_all.pdf")) as pdf:
        for f, room, sid in rooms:
            fig = T100.page(R, B, f, room, sid, plan_fn=side, top_in=7.2)
            pdf.savefig(fig)
            save(fig, f"fig_room_links_side_{room}")
            plt.close(fig)


if __name__ == "__main__":
    main()
