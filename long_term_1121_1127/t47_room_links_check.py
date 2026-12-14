"""
t47: check, room by room, which links t46 counts as "passing over" a room, against the straight line between the nodes.

For each of the 13 booked rooms (t46) and each usable directed link (t23/t37, 165):
  ellipse : the t30 ellipse / ellipsoid (|c-a| + |c-b| <= |a-b| + 1.92 m, in 3-D, cells on the floor of the room) covers
            at least one cell of the room  -> counted by t46
  line    : the straight line between the two nodes, seen from above (2-D), crosses the room rectangle, and the link
            reaches the floor of the room (the room's floor lies between the floors of the two nodes, ends included);
            a link between 2F and 3F is not "over" a 4F room even when the place is the same
Categories:  A = line crosses and counted;  B = counted, but only the edge of the ellipse reaches the room (line outside);
             C = line crosses, but not counted (a link between other floors whose ellipsoid does not reach this floor there)
Also the share of reaction windows of the link in the periods 1-5限 of the class days (11/23-27), T as it is.

Output: fig_room_links_2F / _3F / _4F (.png/.pdf), t47_room_links.csv, t47_room_links_numbers.txt
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t29_map as M                  # noqa: E402
import t30_heat as H                 # noqa: E402
import t45_schedule_check as S       # noqa: E402
from t46_rooms_all import ROOMS      # noqa: E402

OUT = os.path.join(HERE, "t47_room_links_numbers.txt")
LINES = []
CAT = {"A": ("#b91c1c", "-", 2.2, "線が部屋の上を通る（数えている）"),
       "B": ("#ea8c2e", (0, (5, 3)), 1.6, "線は通らない。だ円の端だけかかる（数えている）"),
       "C": ("#7c8794", (0, (1.5, 2.5)), 1.4, "線は上を通るが、数えていない（ほかの階どうしのリンク）")}


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def shape(sid):
    return {r["id"]: r for f in M.FLOORS for r in M.shapes(f)}[sid]


def crosses(a, b, r, n=600):
    """does the 2-D segment between nodes a and b pass over the rectangle r"""
    A, B = M.NODES[a], M.NODES[b]
    t = np.linspace(0, 1, n)
    x = A["x"] + (B["x"] - A["x"]) * t
    y = A["y"] + (B["y"] - A["y"]) * t
    return bool(((x >= r["x0"]) & (x <= r["x1"]) & (y >= r["y0"]) & (y <= r["y1"])).any())


def table(J):
    links = list(J["links"])
    inp = np.zeros(len(J["d"]), bool)
    for d in S.CLASS_DAYS:
        for p in range(1, 6):
            inp |= S.in_period(J, d, p)
    q = J["lab"][inp]
    react = (q == 2).sum(0) / np.maximum((q >= 0).sum(0), 1)
    G = H.grid()
    rows = []
    for f, rooms in ROOMS.items():
        for room, sid in rooms:
            r = shape(sid)
            m = (G["floor"] == f) & (G["x"] >= r["x0"]) & (G["x"] <= r["x1"]) & (G["y"] >= r["y0"]) & (G["y"] <= r["y1"])
            W = H.weights(links, dict(x=G["x"][m], y=G["y"][m], floor=G["floor"][m]))
            for i, l in enumerate(links):
                a, b = map(int, l.split("-"))
                fa, fb = M.NODES[a]["floor"], M.NODES[b]["floor"]
                cov, line = int(W[i].sum()), crosses(a, b, r) and min(fa, fb) <= f <= max(fa, fb)
                cat = "A" if cov and line else "B" if cov else "C" if line else ""
                if cat:
                    rows.append(dict(floor=f, room=room, link=l, a=a, b=b, fa=M.NODES[a]["floor"], fb=M.NODES[b]["floor"],
                                     category=cat, cells=cov, room_cells=int(m.sum()), line_crosses=line,
                                     reaction_in_periods=round(float(react[i]), 4)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "t47_room_links.csv"), index=False)
    for (f, room), g in R.groupby(["floor", "room"], sort=False):
        c = g.category.value_counts()
        note(f"[{f}F {room}] counted {int((g.category != 'C').sum())} (A {c.get('A', 0)}, B {c.get('B', 0)}), "
             f"line crosses but not counted C {c.get('C', 0)}")
        for cat in "ABC":
            h = g[g.category == cat]
            if len(h):
                note(f"    {cat}: " + ", ".join(f"{x.link} ({x.cells}/{x.room_cells}, {x.reaction_in_periods:.0%})" for x in h.itertuples()))
    return R


def pairs(g):
    """one row per node pair: the directions present, its category (A > B > C) and the reaction of each direction"""
    out = {}
    for x in g.itertuples():
        k = (min(x.a, x.b), max(x.a, x.b))
        o = out.setdefault(k, dict(dirs=[], cat=x.category, cells=x.cells))
        o["dirs"].append((x.a, x.b, x.reaction_in_periods))
        o["cat"] = min(o["cat"], x.category)
        o["cells"] = max(o["cells"], x.cells)
    return out


def panel(ax, tx, f, room, sid, g):
    import matplotlib.patches as mp
    r = shape(sid)
    M.draw_plan(ax, f, names=True, fs=5.5, mute=True)
    ax.add_patch(mp.Rectangle((r["x0"], r["y0"]), r["x1"] - r["x0"], r["y1"] - r["y0"], facecolor="#ffd54a", alpha=0.75,
                              edgecolor="#a16207", lw=2.2, zorder=6))
    P = pairs(g)
    seen = {}
    used_nodes = set()
    for (a, b), o in sorted(P.items(), key=lambda kv: "CBA".index(kv[1]["cat"])):
        A, B = M.NODES[a], M.NODES[b]
        key = tuple(sorted([(A["x"], A["y"]), (B["x"], B["y"])]))
        k = seen.get(key, 0)
        seen[key] = k + 1
        dx, dy = B["x"] - A["x"], B["y"] - A["y"]
        L = max(np.hypot(dx, dy), 1e-6)
        off = (k - 0) * 3.0 * np.array([-dy / L, dx / L])          # parallel lines for pairs between the same two places
        col, ls, lw, _ = CAT[o["cat"]]
        ax.plot([A["x"] + off[0], B["x"] + off[0]], [A["y"] + off[1], B["y"] + off[1]], color=col, ls=ls, lw=lw, zorder=8,
                solid_capstyle="round")
        used_nodes |= {a, b}
    for n in used_nodes:
        d = M.NODES[n]
        same = d["floor"] == f
        ax.scatter([d["x"]], [d["y"]], s=150 if same else 120, color="white" if same else "#eef2f7",
                   edgecolor="#1c1c1c" if same else "#5b6470", lw=1.1, zorder=12, ls="-" if same else "--")
        ax.text(d["x"], d["y"], str(n), ha="center", va="center", fontsize=7 if same else 6.2, zorder=13,
                color="#111111" if same else "#3a4250")
    ax.set_xlim(M.XLIM[0] + 40, M.XLIM[1]); ax.set_ylim(M.YLIM[1], M.YLIM[0])
    ax.set_aspect("equal"); ax.axis("off")
    label = "5271 多目的教室（イコバ）" if room == "5271" else room
    nA = sum(o["cat"] == "A" for o in P.values()); nB = sum(o["cat"] == "B" for o in P.values()); nC = sum(o["cat"] == "C" for o in P.values())
    ax.set_title(f"{f}F {label}：数えている組 {nA + nB}（線が通る {nA}・端だけ {nB}）、線は通るが数えていない組 {nC}",
                 fontsize=10.5, loc="left")
    # list on the right
    tx.axis("off")
    items = sorted(P.items(), key=lambda kv: ("ABC".index(kv[1]["cat"]), kv[0]))
    ncol = 1 if len(items) <= 16 else 2
    per = int(np.ceil(len(items) / ncol))
    for j, ((a, b), o) in enumerate(items):
        c, rr = divmod(j, per)
        col = CAT[o["cat"]][0]
        fl = lambda n: f"{M.NODES[n]['floor']}F"
        dirs = "、".join(f"{x}→{y} {v:.0%}" for x, y, v in o["dirs"])
        tx.text(c * 0.5, 1 - (rr + 0.5) / max(per, 13), f"■", color=col, fontsize=8, va="center", transform=tx.transAxes)
        tx.text(c * 0.5 + 0.045, 1 - (rr + 0.5) / max(per, 13),
                f"{a}({fl(a)})–{b}({fl(b)})  {o['cells']}/{shape(sid) and g.room_cells.iloc[0]} マス  {dirs}",
                fontsize=6.6 if ncol == 2 else 7.4, va="center", transform=tx.transAxes, color="#222222")


def figures(R):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from common import save
    M._font()
    for f, rooms in ROOMS.items():
        n = len(rooms)
        fig = plt.figure(figsize=(17, 3.55 * n + 1.3))
        top = 1 - 1.15 / (3.55 * n + 1.3)
        h = (top - 0.01) / n
        for k, (room, sid) in enumerate(rooms):
            y0 = top - (k + 1) * h
            ax = fig.add_axes([0.005, y0 + 0.01 * h, 0.6, 0.9 * h])
            tx = fig.add_axes([0.615, y0 + 0.04 * h, 0.38, 0.8 * h])
            panel(ax, tx, f, room, sid, R[R.room == room])
        handles = [Line2D([], [], color=c, ls=ls, lw=lw, label=lab) for c, ls, lw, lab in CAT.values()]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.55 / (3.55 * n + 1.3)), ncol=3,
                   frameon=False, fontsize=10)
        fig.text(0.005, 1 - 0.12 / (3.55 * n + 1.3), f"{f} 階の部屋の上を通るリンクの確かめ（上から見た図、黄色＝その部屋）", fontsize=15, va="top")
        fig.text(0.615, 1 - 0.62 / (3.55 * n + 1.3),
                 "右の表：組（ノード番号と階）、だ円がかかるマスの数／部屋のマスの数、\n向きごとの「反応あり」（授業日の 1〜5 限の中）。点線の丸＝ほかの階のノード。",
                 fontsize=9, va="top", color="#444444")
        save(fig, f"fig_room_links_{f}F")


def main():
    J = H.judgement()
    R = table(J)
    figures(R)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
