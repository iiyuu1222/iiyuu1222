"""
t62: for each room of the 13-room figures (fig_sched_rooms_all_w1 / _w2; 5271 left out as there), the nodes whose links
are used for that room. A link is used for a room when it was usable in that week (t53 rule) and its ellipse (t30)
covers at least one cell of the room (t46). A pair of nodes is drawn once (either direction).

Drawing: the plan of the room's floor seen from above, the room in yellow. Lines join the two nodes of each pair:
solid = used in both weeks, dashed blue = week 1 only, dashed orange = week 2 only. Nodes on the room's floor are
circles (red = used); nodes on other floors are tags "3F 13", moved a little up (higher floor) or down (lower floor)
from their place, with a thin line to the real place (as t47).

The same on the 3-D map (floors 2-4 seen obliquely, as t44/t48): fig_room_nodes3d.

Output fig_room_nodes, fig_room_nodes3d (.png/.pdf), t62_room_nodes.csv, t62_room_nodes_numbers.txt
"""
import os

import numpy as np
import pandas as pd

import two_weeks as W
import t29_map as M
from t46_rooms_all import ROOMS, NO_TRUTH
from t47_room_links_check import shape, where, FLOOR_TAG, FLOOR_EDGE

N = W.Notes(os.path.join(W.HERE, "t62_room_nodes_numbers.txt"))
STY = {"both": dict(color="#b91c1c", ls="-", lw=2.0, label="両方の週で使う"),
       "w1": dict(color="#2a6fb0", ls=(0, (4, 2.5)), lw=1.8, label="第 1 週だけ"),
       "w2": dict(color="#d0632b", ls=(0, (4, 2.5)), lw=1.8, label="第 2 週だけ")}


def room_pairs(J):
    links = list(J["links"])
    R = W.rooms_over(links)
    out = {}
    for room, idx in R.items():
        P = {}
        for i in idx:
            k = W.pair_key(links[i])
            for w, use in (("w1", J["use_w1"]), ("w2", J["use_w2"])):
                if use[i]:
                    P.setdefault(k, set()).add(w)
        out[room] = {k: ("both" if v == {"w1", "w2"} else next(iter(v))) for k, v in P.items()}
    return out


def panel(ax, f, room, sid, P):
    import matplotlib.patches as mp
    r = shape(sid)
    M.draw_plan(ax, f, names=True, fs=5.5, mute=True)
    ax.add_patch(mp.Rectangle((r["x0"], r["y0"]), r["x1"] - r["x0"], r["y1"] - r["y0"], facecolor="#ffd54a", alpha=0.75,
                              edgecolor="#a16207", lw=2.0, zorder=6))
    used = set()
    seen = {}
    for (a, b), w in sorted(P.items(), key=lambda kv: ["w1", "w2", "both"].index(kv[1])):
        (xa, ya), (xb, yb) = where(a, f), where(b, f)
        key = tuple(sorted([(xa, ya), (xb, yb)]))
        k = seen.get(key, 0)
        seen[key] = k + 1
        dx, dy = xb - xa, yb - ya
        L = max(np.hypot(dx, dy), 1e-6)
        off = k * 2.6 * np.array([-dy / L, dx / L])
        s = STY[w]
        ax.plot([xa + off[0], xb + off[0]], [ya + off[1], yb + off[1]], color=s["color"], ls=s["ls"], lw=s["lw"],
                zorder=10 if w == "both" else 9, solid_capstyle="round", alpha=0.9)
        used |= {a, b}
    for n, d in M.NODES.items():
        if d["floor"] == f:
            x, y = d["x"], d["y"]
            on = n in used
            ax.scatter([x], [y], s=190 if on else 120, color="#b91c1c" if on else "white",
                       edgecolor="#1c1c1c" if on else "#9ca3af", lw=1.2, zorder=14)
            ax.text(x, y, str(n), ha="center", va="center", fontsize=8 if on else 7, zorder=15,
                    color="white" if on else "#9ca3af")
    for n in used:
        d = M.NODES[n]
        if d["floor"] == f:
            continue
        x, y = where(n, f)
        ax.plot([d["x"], x], [d["y"], y], color=FLOOR_EDGE[d["floor"]], lw=0.8, zorder=13)
        ax.text(x, y, f"{d['floor']}F {n}", ha="center", va="center", fontsize=7.2, zorder=15, color="#111111",
                bbox=dict(boxstyle="round,pad=0.22", fc=FLOOR_TAG[d["floor"]], ec="#b91c1c", lw=1.3))
    ax.set_xlim(M.XLIM[0] + 34, M.XLIM[1])
    ax.set_ylim(M.YLIM[1] + 8, M.YLIM[0] - 26)
    ax.set_aspect("equal")
    ax.axis("off")
    nodes = sorted(used, key=lambda n: (M.NODES[n]["floor"], n))
    by = "　".join(f"{g}F：" + "・".join(str(n) for n in nodes if M.NODES[n]["floor"] == g)
                  for g in M.FLOORS if any(M.NODES[n]["floor"] == g for n in nodes))
    ax.set_title(f"{f}F {room}　使うノード　{by if by else 'なし'}　（組 {len(P)}）", fontsize=11.5, loc="left")
    return nodes


def panel_3d(ax, f, room, sid, P):
    """the same on the 3-D map of t44/t48 (floors 2-4 seen obliquely)"""
    import matplotlib.patches as mp
    import t44_video_lines3d as L4
    r = shape(sid)
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=6, mute=True, nodes=False, floor_labels=True, floor_fs=15, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    u, v = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
    ax.add_patch(mp.Polygon(np.c_[u, v], closed=True, facecolor="#ffd54a", alpha=0.85, edgecolor="#a16207", lw=2.0,
                            zorder=2 + f + 0.5))
    used = set()
    for (a, b), w in sorted(P.items(), key=lambda kv: ["w1", "w2", "both"].index(kv[1])):
        pth, _ = L4.path(a, b)
        st = STY[w]
        ax.plot(pth[:, 0], pth[:, 1], color=st["color"], ls=st["ls"], lw=st["lw"], alpha=0.9, zorder=12 if w == "both" else 11,
                solid_capstyle="round")
        used |= {a, b}
    for n, d in M.NODES.items():
        uu, vv = M.proj(d["x"], d["y"], d["floor"])
        on = n in used
        ax.scatter([uu], [vv], s=230 if on else 120, color="#b91c1c" if on else "white",
                   edgecolor="#1c1c1c" if on else "#9ca3af", lw=1.1, zorder=30)
        ax.text(uu, vv, str(n), ha="center", va="center", fontsize=9 if on else 7, color="white" if on else "#9ca3af", zorder=31)
    ax.set_xlim(-262, 312)
    ax.set_ylim(M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10, M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14)
    ax.set_aspect("equal")
    ax.axis("off")
    nodes = sorted(used, key=lambda n: (M.NODES[n]["floor"], n))
    by = "　".join(f"{g}F：" + "・".join(str(n) for n in nodes if M.NODES[n]["floor"] == g)
                  for g in M.FLOORS if any(M.NODES[n]["floor"] == g for n in nodes))
    ax.set_title(f"{f}F {room}（組 {len(P)}）\n使うノード　{by if by else 'なし'}", fontsize=13, loc="left", linespacing=1.5)


def figure_3d(RP, order):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from common import save
    fig, axes = plt.subplots(4, 3, figsize=(21, 23.5))
    for ax, (f, room, sid) in zip(axes.flat, order):
        panel_3d(ax, f, room, sid, RP[room])
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    used_styles = {v for P in RP.values() for v in P.values()}
    handles = [Line2D([], [], color=STY[w]["color"], ls=STY[w]["ls"], lw=STY[w]["lw"] + 0.6, label=STY[w]["label"])
               for w in ("both", "w1", "w2") if w in used_styles]
    handles.append(Line2D([], [], marker="o", ls="", ms=12, mfc="#b91c1c", mec="#1c1c1c", label="使うノード"))
    handles.append(Line2D([], [], marker="s", ls="", ms=12, mfc="#ffd54a", mec="#a16207", label="その部屋"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=14, bbox_to_anchor=(0.5, -0.003))
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=1.5, w_pad=0.4)
    save(fig, "fig_room_nodes3d")


def main():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from common import save
    J = W.judgement()
    RP = room_pairs(J)
    M._font()
    order = [(f, room, sid) for f, rooms in ROOMS.items() for room, sid in rooms if room not in NO_TRUTH]
    fig, axes = plt.subplots(4, 3, figsize=(19.5, 12.2))
    rows = []
    for ax, (f, room, sid) in zip(axes.flat, order):
        P = RP[room]
        nodes = panel(ax, f, room, sid, P)
        n_w = {w: sum(1 for v in P.values() if v in (w, "both")) for w in ("w1", "w2")}
        N(f"[room] {f}F {room}: nodes {nodes}; pairs {len(P)} (week 1 {n_w['w1']}, week 2 {n_w['w2']}): " +
          ", ".join(f"{a}-{b}{'' if w == 'both' else ' (' + w + ' only)'}" for (a, b), w in sorted(P.items())))
        for (a, b), w in sorted(P.items()):
            rows.append(dict(floor=f, room=room, node_a=a, node_b=b, floor_a=M.NODES[a]["floor"], floor_b=M.NODES[b]["floor"],
                             weeks={"both": "1,2", "w1": "1", "w2": "2"}[w]))
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    used_styles = {v for P in RP.values() for v in P.values()}
    handles = [Line2D([], [], color=STY[w]["color"], ls=STY[w]["ls"], lw=STY[w]["lw"], label=STY[w]["label"])
               for w in ("both", "w1", "w2") if w in used_styles]
    handles.append(Line2D([], [], marker="o", ls="", ms=10, mfc="#b91c1c", mec="#1c1c1c", label="使うノード（その部屋の階）"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=1.2, w_pad=0.6)
    save(fig, "fig_room_nodes")
    figure_3d(RP, order)
    pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t62_room_nodes.csv"), index=False)
    N.save()


if __name__ == "__main__":
    main()
