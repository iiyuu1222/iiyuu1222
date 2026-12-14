"""
t48: the node pairs whose radio did not get through, drawn in 3-D on the current map (floors 2-4 seen obliquely from above).

Pairs and groups from t44_pairs_comm.csv (RSSI sheet, 1 week): used 91, weak 28 (received, but too little to judge),
never 34 (not received once in either direction). Lines are straight, bowed only where a third node lies on them in the
drawing (as in t44). The building is the map of t29 as it is now (building_layout.csv).

Output: fig_lines3d_unreached (.png/.pdf), t48_unreached_numbers.txt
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


def main():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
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

    u_lo, u_hi = -262, 312
    v_lo = M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10
    v_hi = M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14
    h = 11.0
    w = h * (u_hi - u_lo) / (v_hi - v_lo)
    fig = plt.figure(figsize=(w, h + 1.6))
    ax = fig.add_axes([0, 0.08, 1, h / (h + 1.6)])
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=7, mute=True, nodes=False, floor_labels=True, floor_fs=22, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    for g in ("used", "weak", "never"):
        s = STY[g]
        for r in C[C.group == g].itertuples():
            p, _ = L4.path(int(r.a), int(r.b))
            ax.plot(p[:, 0], p[:, 1], color=s["color"], lw=s["lw"], ls=s["ls"], alpha=s["alpha"], zorder=s["z"],
                    solid_capstyle="round")
    M.draw_nodes_3d(ax, size=300, fs=10, zorder=30)
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(v_lo, v_hi)
    ax.set_aspect("equal"); ax.axis("off")
    n = C.group.value_counts()
    fig.text(0.01, 0.995, f"電波が届かなかった組（18 台の 2 台の組 {len(C)} 組、1 週間の RSSI シート）", fontsize=17, va="top")
    handles = [Line2D([], [], color=STY["never"]["color"], lw=2.4, label=f"1 回も届かなかった組 {n['never']}（どちら向きも受信なし）"),
               Line2D([], [], color=STY["weak"]["color"], lw=2.2, ls=(0, (5, 2.5)), label=f"少しだけ届いた組 {n['weak']}（判定に使えない）"),
               Line2D([], [], color=STY["used"]["color"], lw=1.2, label=f"届いた組 {n['used']}（判定に使った。比べるために薄く）")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False, fontsize=11.5)
    nev, wk, us = (C[C.group == g] for g in ("never", "weak", "used"))
    fig.text(0.01, 0.958, f"届かなかった組は遠い組：水平の距離の中央値は、1 回も届かなかった組 {nev.dist_h.median():.0f} m、"
             f"少しだけ届いた組 {wk.dist_h.median():.0f} m、届いた組 {us.dist_h.median():.0f} m。"
             "同じ場所の上下の階のノードは縦に並ぶ。", fontsize=11, va="top", color="#444444")
    save(fig, "fig_lines3d_unreached")
    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
