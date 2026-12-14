"""
t48: the node pairs whose radio did not get through, drawn in 3-D on the current map (floors 2-4 seen obliquely from above).

Pairs and groups from t44_pairs_comm.csv (RSSI sheet, 1 week): used 91, weak 28 (received, but too little to judge),
never 34 (not received once in either direction). Lines are straight, bowed only where a third node lies on them in the
drawing (as in t44). The building is the map of t29 as it is now (building_layout.csv).

The figure has only the pairs that did not get through (red = never, orange dashed = weak), no title and no legend.

A second figure has the pairs that did get through (used 91: blue, solid = both directions usable 74, dashed = one
direction only 17), the same way.

Output: fig_lines3d_unreached, fig_lines3d_reached (.png/.pdf), t48_unreached_numbers.txt
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t29_map as M                       # noqa: E402
import t44_video_lines3d as L4            # noqa: E402  (sets M.HZ = 205: floors drawn further apart, as in the line videos)

OUT = os.path.join(HERE, "t48_unreached_numbers.txt")
STY = {"used": dict(color="#9aa4b1", lw=0.7, ls="-", alpha=0.45, z=11),
       "weak": dict(color="#ea8c2e", lw=1.9, ls=(0, (5, 2.5)), alpha=0.95, z=13),
       "never": dict(color="#c0262d", lw=2.1, ls="-", alpha=0.9, z=14)}


def draw(plt, save, C, groups, name):
    """the current 3-D map with the lines of the given groups only; no title, no legend"""
    u_lo, u_hi = -262, 312
    v_lo = M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10
    v_hi = M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14
    h = 11.0
    w = h * (u_hi - u_lo) / (v_hi - v_lo)
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=7, mute=True, nodes=False, floor_labels=True, floor_fs=22, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    for g, s in groups:
        for r in C[C.group == g].itertuples():
            p, _ = L4.path(int(r.a), int(r.b))
            ax.plot(p[:, 0], p[:, 1], color=s["color"], lw=s["lw"], ls=s["ls"], alpha=s["alpha"], zorder=s["z"],
                    solid_capstyle="round")
    M.draw_nodes_3d(ax, size=300, fs=10, zorder=30)
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(v_lo, v_hi)
    ax.set_aspect("equal"); ax.axis("off")
    save(fig, name)


def main():
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    C = pd.read_csv(os.path.join(HERE, "t44_pairs_comm.csv"))
    lines = []
    for g in ("used", "weak", "never"):
        m = C[C.group == g]
        lines.append(f"[{g}] {len(m)} pairs; floors apart 0/1/2: " + "/".join(str(int((m.dfloor == k).sum())) for k in (0, 1, 2)) +
                     f"; horizontal distance median {m.dist_h.median():.1f} m (min {m.dist_h.min():.1f}, max {m.dist_h.max():.1f})")
    nev = C[C.group == "never"].sort_values("dist_h")
    lines.append("[never] " + ", ".join(f"{int(r.a)}-{int(r.b)} {r.dist_h:.0f} m" for r in nev.itertuples()))
    wk = C[C.group == "weak"].sort_values("dist_h")
    lines.append("[weak] " + ", ".join(f"{int(r.a)}-{int(r.b)} {r.dist_h:.0f} m ({max(r.av_ab, r.av_ba):.1%})" for r in wk.itertuples()))

    used = C[C.group == "used"]
    both = used[used.both.astype(str) == "True"]
    lines.append(f"[used] both directions usable {len(both)}, one direction only {len(used) - len(both)}: " +
                 ", ".join(f"{int(r.a)}-{int(r.b)}" for r in used[used.both.astype(str) != "True"].itertuples()))
    draw(plt, save, C, [("weak", STY["weak"]), ("never", STY["never"])], "fig_lines3d_unreached")
    reached = [("both", dict(color="#1d6fd6", lw=2.0, ls="-", alpha=0.85, z=14)),
               ("one", dict(color="#1d6fd6", lw=1.6, ls=(0, (4, 2.5)), alpha=0.85, z=13))]
    C2 = C.copy()
    C2.loc[C2.group == "used", "group"] = np.where(C2.loc[C2.group == "used", "both"].astype(str) == "True", "both", "one")
    draw(plt, save, C2, reached, "fig_lines3d_reached")
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
