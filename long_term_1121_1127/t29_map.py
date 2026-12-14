# -*- coding: utf-8 -*-
"""
Task 29: the building map, drawn from two editable files.

  building_layout.csv : one row per shape (room, corridor, stairs, EV, WC) with the floors it is on, its kind, its name and
                        its rectangle x0-x1, y0-y1. Units: pixels of the installation map, with the central-corridor node of
                        each floor (8, 11, 15) at (0, 0); x to the east, y to the SOUTH (down on the map). The floors have
                        the same outline; rows with floors "2,3,4" are drawn on all three.
                        kind: classroom (rooms used for classes), lab, room (other rooms), corridor, stairs, ev, wc.
                        Change a number, a name or a floor list and run this file again; every map figure is redrawn.
  building_nodes.csv  : node, floor, x, y (same units), place.

The outlines were read off the installation map by eye (approximate, not surveyed). Only room numbers and kinds of room
are written; no names of people.

Figures: fig_map_plan (the three floors seen from above), fig_map_3d (the three floors stacked, stairs and EV shafts).
Run: python t29_map.py
"""
import os
import csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLOORS = (2, 3, 4)
XLIM = (-288, 288)          # was (-392, 288) with the west wing; -288 keeps the cell grid of t30 (x0 + 40 on a multiple of 4 from -352)
YLIM = (-116, 76)

STYLE = {  # kind: (fill, edge, text colour, label in the legend)
    "classroom": ("#fbdcbc", "#d9955a", "#7a3b06", "教室・演習室（授業で使う部屋）"),
    "lab": ("#dbe7f3", "#93aecb", "#2d4a6b", "研究室"),
    "room": ("#ececec", "#b5b5b5", "#555555", "そのほかの部屋"),
    "corridor": ("#fbf8f2", "#d9d2c5", "#777777", "廊下・ホール"),
    "stairs": ("#7d8894", "#4f5964", "#ffffff", "階段"),
    "ev": ("#3f4b58", "#2a333d", "#ffffff", "エレベーター（EV）"),
    "wc": ("#e2d6ef", "#a58cc4", "#4b3168", "トイレ（WC）"),
}
ORDER = ["corridor", "room", "lab", "classroom", "wc", "ev", "stairs"]


def load_layout(path=None):
    rows = []
    with open(path or os.path.join(HERE, "building_layout.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["floors"] = {int(s) for s in r["floors"].replace(" ", "").split(",") if s}
            for k in ("x0", "x1", "y0", "y1"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def load_nodes(path=None):
    out = {}
    with open(path or os.path.join(HERE, "building_nodes.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[int(r["node"])] = dict(floor=int(r["floor"]), x=float(r["x"]), y=float(r["y"]), place=r["place"], place_ja=r["place_ja"])
    return out


LAYOUT = load_layout()
NODES = load_nodes()


def shapes(floor, kinds=None):
    s = [r for r in LAYOUT if floor in r["floors"] and (kinds is None or r["kind"] in kinds)]
    return sorted(s, key=lambda r: ORDER.index(r["kind"]))


def inside_building(x, y, floor):
    """boolean array: points (x, y) inside any shape of the floor"""
    m = np.zeros(np.shape(x), bool)
    for r in shapes(floor):
        m |= (x >= r["x0"]) & (x <= r["x1"]) & (y >= r["y0"]) & (y <= r["y1"])
    return m


def _font():
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]


# ---------------------------------------------------------------- 2-D plan
def draw_plan(ax, floor, names=True, name_kinds=("classroom", "lab", "room", "wc", "ev", "stairs"), fs=7.5, alpha=1.0,
              mute=False, zorder=1):
    import matplotlib.patches as mp
    import matplotlib.patheffects as pe
    for r in shapes(floor):
        fill, edge, tc, _ = STYLE[r["kind"]]
        if mute:
            fill = {"stairs": "#a9b0b8", "ev": "#8a939c"}.get(r["kind"], "#f4f4f4" if r["kind"] != "corridor" else "#fcfcfc")
            edge = "#c8c8c8"
        w, h = r["x1"] - r["x0"], r["y1"] - r["y0"]
        ax.add_patch(mp.Rectangle((r["x0"], r["y0"]), w, h, facecolor=fill, edgecolor=edge, lw=0.8, alpha=alpha, zorder=zorder))
        if r["kind"] == "stairs":                                 # treads
            n = max(3, int((w if w >= h else h) / 3.2))
            for t in np.linspace(0, 1, n + 2)[1:-1]:
                if w >= h:
                    xx = r["x0"] + t * w; ax.plot([xx, xx], [r["y0"] + 1, r["y1"] - 1], color="#ffffff" if not mute else "#d5d9dd", lw=0.6, zorder=zorder + 0.1)
                else:
                    yy = r["y0"] + t * h; ax.plot([r["x0"] + 1, r["x1"] - 1], [yy, yy], color="#ffffff" if not mute else "#d5d9dd", lw=0.6, zorder=zorder + 0.1)
        if names and r["name"] and r["kind"] in name_kinds:
            txt = r["name"]
            size = fs
            if r["kind"] in ("stairs", "ev", "wc"):
                size = fs - 1
            if w < 22 and len(txt) > 2:
                txt = "\n".join(txt.split(" ")) if " " in txt else txt
            if " " in txt and w < 70:
                txt = txt.replace(" ", "\n")
            col = tc if not mute else "#8a8a8a"
            lx, ly = (r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2
            if r["kind"] == "wc":                              # toilets around an elevator: label in the free band above it
                for e in shapes(floor, kinds=("ev",)):
                    if r["x0"] <= e["x0"] and e["x1"] <= r["x1"] and r["y0"] <= e["y0"] and e["y1"] <= r["y1"]:
                        ly = (r["y0"] + e["y0"]) / 2
            t = ax.text(lx, ly, txt, ha="center", va="center", fontsize=size,
                        color=col, zorder=zorder + 0.3, linespacing=1.0)
            if r["kind"] in ("stairs", "ev"):
                t.set_path_effects([pe.withStroke(linewidth=3.0, foreground=fill)])


def draw_nodes_plan(ax, floor, size=430, fs=11, face="white", edge="#1c1c1c", zorder=20, color_by=None, labels=True):
    for n, d in NODES.items():
        if d["floor"] != floor:
            continue
        fc = face if color_by is None else color_by.get(n, face)
        ax.scatter([d["x"]], [d["y"]], s=size, color=fc, edgecolor=edge, lw=1.4, zorder=zorder)
        if labels:
            ax.text(d["x"], d["y"], str(n), ha="center", va="center", fontsize=fs, color="#111111", zorder=zorder + 0.1)


def plan_axes(ax, floor, label=True, fs=13, label_x=None):
    ax.set_xlim(*XLIM); ax.set_ylim(YLIM[1], YLIM[0])
    ax.set_aspect("equal"); ax.axis("off")
    if label:
        if label_x is None:
            ax.text(XLIM[0] + 2, -20, f"{floor} 階", ha="left", va="center", fontsize=fs + 4, color="#222222")
        else:                                           # right-aligned just west of the building
            ax.text(label_x, -20, f"{floor} 階", ha="right", va="center", fontsize=fs + 4, color="#222222")


def north_arrow(ax, x=270, y=-100, s=14):
    ax.annotate("", xy=(x, y - s), xytext=(x, y + s * 0.4), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.2))
    ax.text(x + 7, y - s * 0.4, "北", fontsize=9, color="#444444", va="center")


def legend_handles(kinds=("classroom", "lab", "room", "corridor", "stairs", "ev", "wc")):
    import matplotlib.patches as mp
    return [mp.Patch(facecolor=STYLE[k][0], edgecolor=STYLE[k][1], label=STYLE[k][3]) for k in kinds]


# ---------------------------------------------------------------- 3-D (oblique) view
HZ = 165.0          # vertical distance between floors in the drawing
SK = (0.42, 0.62)   # how far a point moves right / up when it lies further north


def proj(x, y, floor):
    n = -np.asarray(y, float)                         # northward
    return np.asarray(x, float) + SK[0] * n, (floor - 2) * HZ + SK[1] * n


def draw_3d(ax, names=True, fs=6.5, shafts=True, mute=False, node_size=210, node_fs=8.5, nodes=True, floor_labels=True,
            floors=FLOORS, floor_fs=13, floor_at=None):
    import matplotlib.patches as mp
    import matplotlib.patheffects as pe
    for f in floors:
        # slab edge (thin) under the floor
        for r in shapes(f):
            fill, edge, tc, _ = STYLE[r["kind"]]
            if mute:
                fill = {"stairs": "#a9b0b8", "ev": "#8a939c"}.get(r["kind"], "#f2f2f2" if r["kind"] != "corridor" else "#fbfbfb")
                edge = "#cfcfcf"
            xs = [r["x0"], r["x1"], r["x1"], r["x0"]]; ys = [r["y0"], r["y0"], r["y1"], r["y1"]]
            u, v = proj(xs, ys, f)
            ax.add_patch(mp.Polygon(np.c_[u, v], closed=True, facecolor=fill, edgecolor=edge, lw=0.6, zorder=2 + f))
            if names and r["kind"] == "classroom" and r["name"]:
                cu, cv = proj((r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2, f)
                ax.text(cu, cv, r["name"].split(" ")[0], ha="center", va="center", fontsize=fs, color=tc, zorder=3 + f)
        if floor_labels:
            if floor_at is None:
                u, v = proj(XLIM[0] + 5, 40, f)
                ax.text(u - 8, v, f"{f} 階", ha="right", va="center", fontsize=floor_fs, color="#222222")
            else:                                       # (x, y) on the floor where the label ends, right-aligned
                u, v = proj(floor_at[0], floor_at[1], f)
                ax.text(u, v, f"{f} 階", ha="right", va="center", fontsize=floor_fs, color="#222222")
    if shafts:                                      # stairs and EV run through all floors
        for r in shapes(min(floors), kinds=("stairs", "ev")):
            if not set(floors) <= r["floors"]:
                continue
            cx, cy = (r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2
            u0, v0 = proj(cx, cy, min(floors)); u1, v1 = proj(cx, cy, max(floors))
            ax.plot([u0, u1], [v0, v1], color=STYLE[r["kind"]][0], lw=4.5, alpha=0.35, zorder=1, solid_capstyle="butt")
            ax.plot([u0, u1], [v0, v1], color=STYLE[r["kind"]][1], lw=0.6, ls=(0, (2, 2)), alpha=0.8, zorder=1)
    if nodes:
        draw_nodes_3d(ax, size=node_size, fs=node_fs, floors=floors)
    u0, v0 = proj(XLIM[0], YLIM[1], min(floors)); u1, v1 = proj(XLIM[1], YLIM[0], max(floors))
    ax.set_xlim(u0 - 60, u1 + 8); ax.set_ylim(v0 - 8, v1 + 10)
    ax.set_aspect("equal"); ax.axis("off")


def draw_nodes_3d(ax, size=210, fs=8.5, floors=FLOORS, color_by=None, zorder=30):
    for n, d in NODES.items():
        if d["floor"] not in floors:
            continue
        u, v = proj(d["x"], d["y"], d["floor"])
        fc = "white" if color_by is None else color_by.get(n, "white")
        ax.scatter([u], [v], s=size, color=fc, edgecolor="#1c1c1c", lw=1.1, zorder=zorder)
        ax.text(u, v, str(n), ha="center", va="center", fontsize=fs, zorder=zorder + 0.1)


def link_3d(ax, a, b, **kw):
    da, db = NODES[a], NODES[b]
    ua, va = proj(da["x"], da["y"], da["floor"]); ub, vb = proj(db["x"], db["y"], db["floor"])
    ax.plot([ua, ub], [va, vb], **kw)


# ---------------------------------------------------------------- figures
def fig_plan():
    import matplotlib.pyplot as plt
    from common import save
    _font()
    fig = plt.figure(figsize=(15, 12.6))
    for i, f in enumerate((4, 3, 2)):                     # no title and no legend (2026-12-14); older versions in old_versions/
        ax = fig.add_axes([0.01, 0.672 - i * 0.333, 0.98, 0.326])
        draw_plan(ax, f, fs=8)
        draw_nodes_plan(ax, f)
        plan_axes(ax, f, fs=22, label_x=-232)
        if i == 0:
            north_arrow(ax)
    save(fig, "fig_map_plan")


def fig_3d():
    import matplotlib.pyplot as plt
    from common import save
    _font()
    # no title and no legend (2026-12-14; older versions in old_versions/); the figure is cut to the building and the floor labels
    u_lo, u_hi = -252, 302
    v_lo, v_hi = proj(XLIM[0], YLIM[1], min(FLOORS))[1] - 8, proj(XLIM[1], YLIM[0], max(FLOORS))[1] + 10
    h = 8.2
    fig = plt.figure(figsize=(h * (u_hi - u_lo) / (v_hi - v_lo), h))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    draw_3d(ax, names=True, fs=7.5, node_size=330, node_fs=10.5, floor_fs=24, floor_at=(-182, 30))
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(v_lo, v_hi)
    save(fig, "fig_map_3d")


def main():
    fig_plan()
    fig_3d()
    print("ok")


if __name__ == "__main__":
    main()
