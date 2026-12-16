"""
t62: for each room of the 13-room figures (fig_sched_rooms_all_w1 / _w2; 5271 left out as there), ALL the pairs of nodes
whose ellipse (t30) covers at least one cell of the room ("被っている"), and which of them were used.
Three weeks (three_weeks.py). A pair is used in a week when one of its directions was usable in that week (t23 rule
inside the week); the ellipse is the same for both directions. Pairs that cover the room but were not used are split by
why: received in no week at all (届かない) or received a little but not enough for the judgement (少ない).
(Earlier versions: used pairs only, old_versions/room_nodes_used_only/; two weeks, old_versions/two_weeks_analysis/.)

Drawing (plan of the room's floor, fig_room_nodes; 3-D map of floors 2-4 seen obliquely as t44/t48, fig_room_nodes3d):
the room in yellow; lines: red solid = used in all three weeks, orange solid = used in two weeks, blue dashed = used in
one week, grey = covers the room but not used (dotted = never received). Nodes: red = in a used pair, dark grey = only in pairs
that were not used, white = no pair over the room. On the plan, nodes of other floors are tags "3F 13", moved a little
up (higher floor) or down (lower floor) from their place, with a thin line to the real place (as t47).

Output fig_room_nodes, fig_room_nodes3d (.png/.pdf), t62_room_nodes.csv, t62_room_nodes_numbers.txt
"""
import itertools
import os

import numpy as np
import pandas as pd

import three_weeks as W
import t29_map as M
from t46_rooms_all import ROOMS, NO_TRUTH
from t47_room_links_check import shape, where, FLOOR_TAG, FLOOR_EDGE

N = W.Notes(os.path.join(W.HERE, "t62_room_nodes_numbers.txt"))
STY = {"all": dict(color="#b91c1c", ls="-", lw=2.0, label="使った（3 週とも）", z=12),
       "two": dict(color="#e8871e", ls="-", lw=1.8, label="使った（2 週）", z=11),
       "one": dict(color="#2a6fb0", ls=(0, (4, 2.5)), lw=1.8, label="使った（1 週だけ）", z=11),
       "weak": dict(color="#8b949e", ls="-", lw=1.0, label="使っていない（受信が少ない）", z=9),
       "never": dict(color="#8b949e", ls=(0, (1, 1.8)), lw=1.1, label="使っていない（1 回も届かない）", z=8)}
ORDER = ["never", "weak", "one", "two", "all"]
USED = ("all", "two", "one")
C_USED, C_UNUSED = "#b91c1c", "#6b7280"
WEEKS_USED = {}


def room_pairs(J, X):
    """room -> {pair: status} for every pair of nodes whose ellipse covers the room"""
    nodes = sorted(M.NODES)
    pairs = list(itertools.combinations(nodes, 2))
    R = W.rooms_over([f"{a}-{b}" for a, b in pairs])
    links = list(J["links"])
    used = {}
    for i, lk in enumerate(links):
        k = W.pair_key(lk)
        for w in W.WEEKS:
            if J[f"use_{w}"][i]:
                used.setdefault(k, set()).add(w)
    got = {}
    for a, b in pairs:
        got[(a, b)] = any(c in X.columns and X[c].notna().any() for c in (f"{a}-{b}", f"{b}-{a}"))
    out = {}
    for room, idx in R.items():
        P = {}
        for i in idx:
            k = pairs[i]
            if k in used:
                P[k] = {3: "all", 2: "two", 1: "one"}[len(used[k])]
                WEEKS_USED[k] = ",".join(w[1] for w in sorted(used[k]))
            else:
                P[k] = "weak" if got[k] else "never"
        out[room] = P
    return out


def node_sets(P):
    u = {n for k, s in P.items() if s in USED for n in k}
    c = {n for k in P for n in k} - u
    return u, c


def title(f, room, P):
    u, c = node_sets(P)
    nu = sum(s in USED for s in P.values())
    by = "　".join(f"{g}F：" + "・".join(str(n) for n in sorted(u) if M.NODES[n]["floor"] == g)
                  for g in M.FLOORS if any(M.NODES[n]["floor"] == g for n in u))
    return f"{f}F {room}　被っている組 {len(P)}（使った {nu}）\n使ったノード　{by if by else 'なし'}"


def panel(ax, f, room, sid, P):
    import matplotlib.patches as mp
    r = shape(sid)
    M.draw_plan(ax, f, names=True, fs=5.5, mute=True)
    ax.add_patch(mp.Rectangle((r["x0"], r["y0"]), r["x1"] - r["x0"], r["y1"] - r["y0"], facecolor="#ffd54a", alpha=0.75,
                              edgecolor="#a16207", lw=2.0, zorder=6))
    seen = {}
    for (a, b), st in sorted(P.items(), key=lambda kv: ORDER.index(kv[1])):
        (xa, ya), (xb, yb) = where(a, f), where(b, f)
        key = tuple(sorted([(xa, ya), (xb, yb)]))
        k = seen.get(key, 0)
        seen[key] = k + 1
        dx, dy = xb - xa, yb - ya
        L = max(np.hypot(dx, dy), 1e-6)
        off = k * 2.6 * np.array([-dy / L, dx / L])
        s = STY[st]
        ax.plot([xa + off[0], xb + off[0]], [ya + off[1], yb + off[1]], color=s["color"], ls=s["ls"], lw=s["lw"],
                zorder=s["z"], solid_capstyle="round", alpha=0.9)
    u, c = node_sets(P)
    for n, d in M.NODES.items():
        if d["floor"] != f:
            continue
        col = C_USED if n in u else (C_UNUSED if n in c else "white")
        ax.scatter([d["x"]], [d["y"]], s=190 if col != "white" else 120, color=col,
                   edgecolor="#1c1c1c" if col != "white" else "#9ca3af", lw=1.2, zorder=14)
        ax.text(d["x"], d["y"], str(n), ha="center", va="center", fontsize=8 if col != "white" else 7, zorder=15,
                color="white" if col != "white" else "#9ca3af")
    for n in sorted(u | c):
        d = M.NODES[n]
        if d["floor"] == f:
            continue
        x, y = where(n, f)
        ax.plot([d["x"], x], [d["y"], y], color=FLOOR_EDGE[d["floor"]], lw=0.8, zorder=13)
        ax.text(x, y, f"{d['floor']}F {n}", ha="center", va="center", fontsize=7.2, zorder=15, color="#111111",
                bbox=dict(boxstyle="round,pad=0.22", fc=FLOOR_TAG[d["floor"]], ec=C_USED if n in u else C_UNUSED,
                          lw=1.4 if n in u else 0.9))
    ax.set_xlim(M.XLIM[0] + 34, M.XLIM[1])
    ax.set_ylim(M.YLIM[1] + 8, M.YLIM[0] - 26)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title(f, room, P), fontsize=11.5, loc="left", linespacing=1.5)


def panel_3d(ax, f, room, sid, P):
    import matplotlib.patches as mp
    import t44_video_lines3d as L4
    r = shape(sid)
    n0 = len(ax.patches)
    M.draw_3d(ax, names=True, fs=6, mute=True, nodes=False, floor_labels=True, floor_fs=15, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        fc = ptc.get_facecolor()
        if fc[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    uu, vv = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
    ax.add_patch(mp.Polygon(np.c_[uu, vv], closed=True, facecolor="#ffd54a", alpha=0.85, edgecolor="#a16207", lw=2.0,
                            zorder=2 + f + 0.5))
    for (a, b), st in sorted(P.items(), key=lambda kv: ORDER.index(kv[1])):
        pth, _ = L4.path(a, b)
        s = STY[st]
        ax.plot(pth[:, 0], pth[:, 1], color=s["color"], ls=s["ls"], lw=s["lw"], alpha=0.9, zorder=s["z"], solid_capstyle="round")
    u, c = node_sets(P)
    for n, d in M.NODES.items():
        x, y = M.proj(d["x"], d["y"], d["floor"])
        col = C_USED if n in u else (C_UNUSED if n in c else "white")
        ax.scatter([x], [y], s=230 if col != "white" else 120, color=col,
                   edgecolor="#1c1c1c" if col != "white" else "#9ca3af", lw=1.1, zorder=30)
        ax.text(x, y, str(n), ha="center", va="center", fontsize=9 if col != "white" else 7,
                color="white" if col != "white" else "#9ca3af", zorder=31)
    ax.set_xlim(-262, 312)
    ax.set_ylim(M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10, M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title(f, room, P), fontsize=13, loc="left", linespacing=1.5)


def legend(fig, RP, fs, ms):
    from matplotlib.lines import Line2D
    present = {v for P in RP.values() for v in P.values()}
    h = [Line2D([], [], color=STY[w]["color"], ls=STY[w]["ls"], lw=STY[w]["lw"] + 0.6, label=STY[w]["label"])
         for w in ("all", "two", "one", "weak", "never") if w in present]
    h += [Line2D([], [], marker="o", ls="", ms=ms, mfc=C_USED, mec="#1c1c1c", label="使ったノード"),
          Line2D([], [], marker="o", ls="", ms=ms, mfc=C_UNUSED, mec="#1c1c1c", label="被っているが使っていないノード"),
          Line2D([], [], marker="s", ls="", ms=ms, mfc="#ffd54a", mec="#a16207", label="その部屋")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=fs, bbox_to_anchor=(0.5, -0.004))


def main():
    import matplotlib.pyplot as plt
    from common import save
    t, X = W.data()
    J = W.judgement()
    RP = room_pairs(J, X)
    M._font()
    order = [(f, room, sid) for f, rooms in ROOMS.items() for room, sid in rooms if room not in NO_TRUTH]
    rows = []
    for f, room, sid in order:
        P = RP[room]
        u, c = node_sets(P)
        cnt = {s: sum(v == s for v in P.values()) for s in ORDER}
        N(f"[room] {f}F {room}: pairs over the room {len(P)}; used {cnt['all'] + cnt['two'] + cnt['one']} (all three weeks {cnt['all']}, "
          f"two weeks {cnt['two']}, one week {cnt['one']}); not used {cnt['weak'] + cnt['never']} (received a little {cnt['weak']}, "
          f"never {cnt['never']}); nodes used {sorted(u)}, nodes only in unused pairs {sorted(c)}")
        N("        " + ", ".join(f"{a}-{b} {s}" for (a, b), s in sorted(P.items(), key=lambda kv: (ORDER[::-1].index(kv[1]), kv[0]))))
        for (a, b), s in sorted(P.items()):
            rows.append(dict(floor=f, room=room, node_a=a, node_b=b, floor_a=M.NODES[a]["floor"], floor_b=M.NODES[b]["floor"],
                             used=s in USED, weeks_used=WEEKS_USED.get((a, b), ""),
                             status={"all": "used in all three weeks", "two": "used in two weeks", "one": "used in one week",
                                     "weak": "not used: received a little", "never": "not used: never received"}[s]))
    fig, axes = plt.subplots(4, 3, figsize=(19.5, 12.8))
    for ax, (f, room, sid) in zip(axes.flat, order):
        panel(ax, f, room, sid, RP[room])
    legend(fig, RP, 11, 10)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2, w_pad=0.6)
    save(fig, "fig_room_nodes")
    fig, axes = plt.subplots(4, 3, figsize=(21, 24.5))
    for ax, (f, room, sid) in zip(axes.flat, order):
        panel_3d(ax, f, room, sid, RP[room])
    legend(fig, RP, 14, 12)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.5, w_pad=0.4)
    save(fig, "fig_room_nodes3d")
    pd.DataFrame(rows).to_csv(os.path.join(W.HERE, "t62_room_nodes.csv"), index=False)
    N.save()


if __name__ == "__main__":
    main()
