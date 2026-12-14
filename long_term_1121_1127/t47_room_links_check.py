"""
t47: check, room by room, which links t46 counts as "passing over" a room, against the straight line between the nodes.

For each of the 13 booked rooms (t46):
  ellipse : the t30 ellipse / ellipsoid (|c-a| + |c-b| <= |a-b| + 1.92 m, in 3-D, cells on the floor of the room) covers
            at least one cell of the room  -> counted by t46 (usable directed links only, 165)
  line    : the straight line between the two nodes, seen from above (2-D), crosses the room rectangle, and the link
            reaches the floor of the room (the room's floor lies between the floors of the two nodes, ends included);
            a link between 2F and 3F is not "over" a 4F room even when the place is the same
Categories (per directed usable link, and per node pair for the drawing):
  A = line crosses and counted;  B = counted, but only the edge of the ellipse reaches the room (line outside);
  C = line crosses, but not counted (a link between floors whose ellipsoid does not reach this floor there);
  D = line crosses, but the pair cannot be used: received too little (weak) or never in the week (t44_pairs_comm.csv)
Also the share of reaction windows of each usable link in the periods 1-5限 of the class days (11/23-27), T as it is.

Drawing: nodes of the room's floor are white circles; nodes of other floors are tags "3F 13" coloured by floor, moved a
little up (higher floor) or down (lower floor) from their place so that the nodes stacked at one place do not cover each
other; a thin line joins a tag to its real place.

Output: fig_room_links_2F / _3F / _4F (.png/.pdf), t47_room_links.csv, t47_room_links_numbers.txt
"""
import itertools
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
CAT = {"A": ("#b91c1c", "-", 2.3, "線が部屋の上を通る（数えている）"),
       "B": ("#ea8c2e", (0, (5, 3)), 1.7, "線は通らない。だ円の端だけかかる（数えている）"),
       "C": ("#2563eb", (0, (1.2, 2.2)), 1.8, "線は上を通るが、数えていない（階をまたぎ、だ円がこの床に届かない）"),
       "D": ("#a3aab3", "-", 1.0, "線は上を通るが、電波が届かない・少ない（使えない組）")}
FLOOR_TAG = {2: "#dbeafe", 3: "#dcfce7", 4: "#f3e8ff"}
FLOOR_EDGE = {2: "#3b6fb6", 3: "#2f8a4c", 4: "#7c4bb3"}
TAG_DY = 11.0          # how far a tag of another floor is moved, per floor of difference (map units, 0.16 m)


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


def reaches(a, b, f):
    fa, fb = M.NODES[a]["floor"], M.NODES[b]["floor"]
    return min(fa, fb) <= f <= max(fa, fb)


def table(J):
    links = list(J["links"])
    inp = np.zeros(len(J["d"]), bool)
    for d in S.CLASS_DAYS:
        for p in range(1, 6):
            inp |= S.in_period(J, d, p)
    q = J["lab"][inp]
    react = (q == 2).sum(0) / np.maximum((q >= 0).sum(0), 1)
    comm = pd.read_csv(os.path.join(HERE, "t44_pairs_comm.csv"))
    comm = {(int(r.a), int(r.b)): r for r in comm.itertuples()}
    G = H.grid()
    rows = []
    for f, rooms in ROOMS.items():
        for room, sid in rooms:
            r = shape(sid)
            m = (G["floor"] == f) & (G["x"] >= r["x0"]) & (G["x"] <= r["x1"]) & (G["y"] >= r["y0"]) & (G["y"] <= r["y1"])
            W = H.weights(links, dict(x=G["x"][m], y=G["y"][m], floor=G["floor"][m]))
            for i, l in enumerate(links):
                a, b = map(int, l.split("-"))
                cov, line = int(W[i].sum()), crosses(a, b, r) and reaches(a, b, f)
                cat = "A" if cov and line else "B" if cov else "C" if line else ""
                if cat:
                    rows.append(dict(floor=f, room=room, link=l, a=a, b=b, fa=M.NODES[a]["floor"], fb=M.NODES[b]["floor"],
                                     category=cat, cells=cov, room_cells=int(m.sum()), line_crosses=line, usable=True,
                                     group="used", reception=np.nan, reaction_in_periods=round(float(react[i]), 4)))
            for a, b in itertools.combinations(sorted(M.NODES), 2):          # pairs that cannot be used
                c = comm[(a, b)]
                if c.group != "used" and crosses(a, b, r) and reaches(a, b, f):
                    rows.append(dict(floor=f, room=room, link=f"{a}-{b}", a=a, b=b, fa=M.NODES[a]["floor"],
                                     fb=M.NODES[b]["floor"], category="D", cells=np.nan, room_cells=int(m.sum()),
                                     line_crosses=True, usable=False, group=c.group,
                                     reception=round(float(max(c.av_ab, c.av_ba)), 4), reaction_in_periods=np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "t47_room_links.csv"), index=False)
    for (f, room), g in R.groupby(["floor", "room"], sort=False):
        c = g.category.value_counts()
        note(f"[{f}F {room}] counted {int(g.category.isin(['A', 'B']).sum())} directed links (A {c.get('A', 0)}, B {c.get('B', 0)}), "
             f"line crosses but not counted C {c.get('C', 0)}; pairs whose line crosses but cannot be used D {c.get('D', 0)} "
             f"(never {int(((g.category == 'D') & (g.group == 'never')).sum())}, weak {int(((g.category == 'D') & (g.group == 'weak')).sum())})")
        for cat in "ABCD":
            h = g[g.category == cat]
            if len(h):
                if cat == "D":
                    note(f"    D: " + ", ".join(f"{x.link} ({'受信なし' if x.group == 'never' else f'受信 {x.reception:.1%}'})" for x in h.itertuples()))
                else:
                    note(f"    {cat}: " + ", ".join(f"{x.link} ({int(x.cells)}/{x.room_cells}, {x.reaction_in_periods:.0%})" for x in h.itertuples()))
    return R


def pairs(g):
    """one entry per node pair: the directions present, its category (A > B > C > D) and the numbers"""
    out = {}
    for x in g.itertuples():
        k = (min(x.a, x.b), max(x.a, x.b))
        o = out.setdefault(k, dict(dirs=[], cat=x.category, cells=0, group=x.group, reception=x.reception))
        if x.usable:
            o["dirs"].append((x.a, x.b, x.reaction_in_periods))
            o["cells"] = max(o["cells"], x.cells)
        o["cat"] = min(o["cat"], x.category)
    return out


def where(n, f):
    """drawing position of node n on a plan of floor f (tags of other floors are moved up / down)"""
    d = M.NODES[n]
    df = d["floor"] - f
    return d["x"], d["y"] - TAG_DY * df


def panel(ax, tx, f, room, sid, g):
    import matplotlib.patches as mp
    r = shape(sid)
    M.draw_plan(ax, f, names=True, fs=5.5, mute=True)
    ax.add_patch(mp.Rectangle((r["x0"], r["y0"]), r["x1"] - r["x0"], r["y1"] - r["y0"], facecolor="#ffd54a", alpha=0.75,
                              edgecolor="#a16207", lw=2.2, zorder=6))
    P = pairs(g)
    seen, used_nodes = {}, set()
    for (a, b), o in sorted(P.items(), key=lambda kv: "DCBA".index(kv[1]["cat"])):
        (xa, ya), (xb, yb) = where(a, f), where(b, f)
        key = tuple(sorted([(xa, ya), (xb, yb)]))
        k = seen.get(key, 0)
        seen[key] = k + 1
        dx, dy = xb - xa, yb - ya
        L = max(np.hypot(dx, dy), 1e-6)
        off = k * 2.6 * np.array([-dy / L, dx / L])          # parallel lines for pairs between the same two places
        col, ls, lw, _ = CAT[o["cat"]]
        ax.plot([xa + off[0], xb + off[0]], [ya + off[1], yb + off[1]], color=col, ls=ls, lw=lw,
                zorder={"D": 7, "C": 8, "B": 9, "A": 10}[o["cat"]], solid_capstyle="round", alpha=0.9 if o["cat"] != "D" else 0.8)
        used_nodes |= {a, b}
    for n in used_nodes:
        d = M.NODES[n]
        x, y = where(n, f)
        if d["floor"] == f:
            ax.scatter([x], [y], s=170, color="white", edgecolor="#1c1c1c", lw=1.2, zorder=14)
            ax.text(x, y, str(n), ha="center", va="center", fontsize=7.5, zorder=15)
        else:
            ax.plot([d["x"], x], [d["y"], y], color=FLOOR_EDGE[d["floor"]], lw=0.8, zorder=13)
            ax.text(x, y, f"{d['floor']}F {n}", ha="center", va="center", fontsize=6.6, zorder=15, color="#1f2937",
                    bbox=dict(boxstyle="round,pad=0.22", fc=FLOOR_TAG[d["floor"]], ec=FLOOR_EDGE[d["floor"]], lw=0.9))
    ax.set_xlim(M.XLIM[0] + 34, M.XLIM[1]); ax.set_ylim(M.YLIM[1] + 8, M.YLIM[0] - 26)
    ax.set_aspect("equal"); ax.axis("off")
    label = "5271 多目的教室（イコバ）" if room == "5271" else room
    n = {c: sum(o["cat"] == c for o in P.values()) for c in "ABCD"}
    ax.set_title(f"{f}F {label}：数えている組 {n['A'] + n['B']}（線が通る {n['A']}・端だけ {n['B']}）、"
                 f"線は通るが数えていない {n['C']}、線は通るが使えない組 {n['D']}", fontsize=10.5, loc="left")
    # list on the right
    tx.axis("off")
    items = sorted(P.items(), key=lambda kv: ("ABCD".index(kv[1]["cat"]), kv[0]))
    ncol = 1 if len(items) <= 18 else 2
    per = int(np.ceil(len(items) / ncol))
    rows = max(per, 16)
    fl = lambda n: f"{M.NODES[n]['floor']}F"
    for j, ((a, b), o) in enumerate(items):
        c, rr = divmod(j, per)
        col = CAT[o["cat"]][0]
        cross = "（階をまたぐ）" if M.NODES[a]["floor"] != M.NODES[b]["floor"] else ""
        if o["cat"] == "D":
            what = "1 回も受信なし" if o["group"] == "never" else f"受信 {o['reception']:.1%} だけ"
            s = f"{a}({fl(a)})–{b}({fl(b)}){cross}  {what}"
        else:
            dirs = "、".join(f"{x}→{y} {v:.0%}" for x, y, v in o["dirs"])
            s = f"{a}({fl(a)})–{b}({fl(b)}){cross}  {int(o['cells'])}/{int(g.room_cells.iloc[0])} マス  {dirs}"
        y = 1 - (rr + 0.5) / rows
        tx.text(c * 0.5, y, "■", color=col, fontsize=8, va="center", transform=tx.transAxes)
        tx.text(c * 0.5 + 0.04, y, s, fontsize=6.3 if ncol == 2 else 7.2, va="center", transform=tx.transAxes, color="#222222")


def figures(R):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from common import save
    M._font()
    for f, rooms in ROOMS.items():
        n = len(rooms)
        H_ = 3.9 * n + 1.6
        fig = plt.figure(figsize=(18, H_))
        top = 1 - 1.45 / H_
        h = (top - 0.005) / n
        for k, (room, sid) in enumerate(rooms):
            y0 = top - (k + 1) * h
            ax = fig.add_axes([0.005, y0 + 0.01 * h, 0.6, 0.9 * h])
            tx = fig.add_axes([0.615, y0 + 0.04 * h, 0.38, 0.8 * h])
            panel(ax, tx, f, room, sid, R[R.room == room])
        handles = [Line2D([], [], color=c, ls=ls, lw=lw, label=lab) for c, ls, lw, lab in CAT.values()]
        handles += [Patch(fc=FLOOR_TAG[x], ec=FLOOR_EDGE[x], label=f"{x}F のノード（ほかの階）") for x in M.FLOORS if x != f]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.5 / H_), ncol=3, frameon=False, fontsize=10)
        fig.text(0.005, 1 - 0.1 / H_, f"{f} 階の部屋の上を通るリンクの確かめ（上から見た図、黄色＝その部屋、白い丸＝{f} 階のノード）",
                 fontsize=15, va="top")
        fig.text(0.64, 1 - 0.55 / H_,
                 "右の表：組（ノード番号と階）、だ円がかかるマスの数／部屋のマスの数、向きごとの「反応あり」\n"
                 "（授業日の 1〜5 限の中）。使えない組は 1 週間の受信の割合。ほかの階のノードの札は、\n"
                 "上の階なら少し上、下の階なら少し下にずらし、細い線で本当の場所とつないだ。",
                 fontsize=9, va="top", color="#444444")
        save(fig, f"fig_room_links_{f}F")


def main():
    J = H.judgement()
    R = table(J)
    figures(R)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
