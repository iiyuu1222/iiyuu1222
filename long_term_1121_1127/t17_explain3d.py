# -*- coding: utf-8 -*-
"""
3-D (oblique projection) explanation figures, Japanese labels, for readers who do not know the data.

  fig_3d_setup    the building: three floors stacked, rooms, the 18 nodes (6 per floor, at the same places on every floor)
  fig_3d_idea     how "people between two nodes" is judged, drawn as nodes on stands and a person standing in the room
  fig_3d_class    where people were in class periods, from the RSSI only (weekdays 11/23-27)
  fig_3d_break    where people moved in breaks
                  numbers from t15_rooms.csv (rooms with a node inside) and t17_between_summary.csv (lines between two nodes)

Room outlines: read off the installation map by eye (t17_between.ZONES), approximate.
"""
from t17_between import *
import matplotlib.patches as mpatches

plt.rcParams["font.sans-serif"] = ["IPAPGothic", "IPAGothic"] + plt.rcParams["font.sans-serif"]

K, ANG = 0.85, np.deg2rad(38)          # oblique projection: depth (north) goes up and to the right
H = 150                                # floor-to-floor height in drawing units
FLOOR_Z = {2: 0, 3: H, 4: 2 * H}
BX0, BX1, BD0, BD1 = -210, 268, -76, 116   # building footprint: x (east), d (north) = -y of NODE_INFO
PERSON = "#3a3a3a"
ROOM_FLOOR, ROOM_BACK, ROOM_FRONT = "#eeeeee", "#e2e2e2", "#cdcdcd"
ORANGE_FILL, BLUE_FILL, GREEN_FILL = "#fbd3bd", "#cfe3fa", "#c4efe5"


def P(x, d, z):
    return x + K * d * np.cos(ANG), K * d * np.sin(ANG) + z


def poly(ax, pts, **kw):
    ax.add_patch(mpatches.Polygon([P(*p) for p in pts], closed=True, **kw))


def zone_xd(z):
    x0, x1, y0, y1 = ZONES[z]
    return x0, x1, -y1, -y0          # d0 (south) .. d1 (north)


def person(ax, x, d, z, s=1.0, color=PERSON, zorder=20):
    u, v = P(x, d, z)
    ax.add_patch(mpatches.Circle((u, v + 15.5 * s), 3.3 * s, color=color, zorder=zorder))
    ax.add_patch(mpatches.FancyBboxPatch((u - 3.4 * s, v), 6.8 * s, 11 * s, boxstyle="round,pad=0,rounding_size=2.2",
                                         color=color, zorder=zorder))


def slab(ax, f, fill="#fbfbfb"):
    z = FLOOR_Z[f]
    poly(ax, [(BX0, BD0, z - 5), (BX1, BD0, z - 5), (BX1, BD0, z), (BX0, BD0, z)], facecolor="#dcdcdc", edgecolor="#bdbdbd", lw=0.6, zorder=1)
    poly(ax, [(BX1, BD0, z - 5), (BX1, BD1, z - 5), (BX1, BD1, z), (BX1, BD0, z)], facecolor="#cfcfcf", edgecolor="#bdbdbd", lw=0.6, zorder=1)
    poly(ax, [(BX0, BD0, z), (BX1, BD0, z), (BX1, BD1, z), (BX0, BD1, z)], facecolor=fill, edgecolor="#bdbdbd", lw=0.8, zorder=1)


def room(ax, zkey, f, fill=ROOM_FLOOR, wall=10, label=True, fs=7.5, zorder=3):
    x0, x1, d0, d1 = zone_xd(zkey)
    z = FLOOR_Z[f]
    if wall:   # far walls (north, west) behind the floor
        poly(ax, [(x0, d1, z), (x1, d1, z), (x1, d1, z + wall), (x0, d1, z + wall)], facecolor=ROOM_BACK, edgecolor=ROOM_FRONT,
             lw=0.4, zorder=zorder - 0.1)
        poly(ax, [(x0, d0, z), (x0, d1, z), (x0, d1, z + wall), (x0, d0, z + wall)], facecolor=ROOM_BACK, edgecolor=ROOM_FRONT,
             lw=0.4, zorder=zorder - 0.1)
    poly(ax, [(x0, d0, z), (x1, d0, z), (x1, d1, z), (x0, d1, z)], facecolor=fill, edgecolor=ROOM_FRONT, lw=0.6, zorder=zorder)
    if wall:   # near walls (south, east), see-through
        poly(ax, [(x0, d0, z), (x1, d0, z), (x1, d0, z + wall), (x0, d0, z + wall)], facecolor=ROOM_FRONT, edgecolor="#b8b8b8",
             lw=0.4, alpha=0.55, zorder=zorder + 0.1)
        poly(ax, [(x1, d0, z), (x1, d1, z), (x1, d1, z + wall), (x1, d0, z + wall)], facecolor=ROOM_FRONT, edgecolor="#b8b8b8",
             lw=0.4, alpha=0.55, zorder=zorder + 0.1)
    if label:
        nm = room_name(zkey, f)
        nm = {"4F room (no number)": "番号なし", "grad room": "院生室"}.get(nm, nm)
        u, v = P(x0 + 0.62 * (x1 - x0), d1 - 0.22 * (d1 - d0), z)
        ax.text(u, v, nm, ha="center", va="center", fontsize=fs, color=INK2, zorder=zorder + 0.2)


def node_xyz(n, lift=8):
    f, _, x, y = NODE_INFO[n]
    return x, -y, FLOOR_Z[f] + lift


def draw_nodes(ax, f, s=95, fs=6.5, zorder=12):
    for n, (fl, _, x, y) in NODE_INFO.items():
        if fl == f:
            u, v = P(*node_xyz(n))
            u0, v0 = P(x, -y, FLOOR_Z[f])
            ax.plot([u0, u], [v0, v], color=INK2, lw=0.8, zorder=zorder - 0.5)
            ax.scatter([u], [v], s=s, color="white", edgecolor=INK2, lw=0.8, zorder=zorder)
            ax.text(u, v, str(n), ha="center", va="center", fontsize=fs, zorder=zorder + 0.1)


def link(ax, a, b, **kw):
    (ua, va), (ub, vb) = P(*node_xyz(a)), P(*node_xyz(b))
    ax.plot([ua, ub], [va, vb], **kw)


def building(ax, fills=None, label_rooms=True, floor_labels="right"):
    fills = fills or {}
    for (x, d) in [(BX0, BD1), (BX1, BD1), (BX0, BD0), (BX1, BD0)]:     # pillars at the corners
        (u0, v0), (u1, v1) = P(x, d, -5), P(x, d, FLOOR_Z[4] + 30)
        ax.plot([u0, u1], [v0, v1], color="#e6e6e6", lw=0.8, zorder=0)
    order = sorted(ZONES, key=lambda zk: -ZONES[zk][3])            # far (north) rooms first
    for f in (2, 3, 4):
        slab(ax, f)
        for zk in order:
            if zk in CLASSROOMS:
                room(ax, zk, f, fill=fills.get((f, zk), ROOM_FLOOR), label=label_rooms)
            elif (f, zk) in fills:
                room(ax, zk, f, fill=fills[(f, zk)], wall=0, label=False, zorder=2)
        if floor_labels is None:
            continue
        if floor_labels == "right":
            u, v = P(BX1, BD0, FLOOR_Z[f])
            ax.text(u + 10, v - 2, f"{f} 階", ha="left", va="center", fontsize=13, color=INK)
        else:
            u, v = P(BX0, BD0, FLOOR_Z[f])
            ax.text(u - 10, v - 2, f"{f} 階", ha="right", va="center", fontsize=13, color=INK)


def limits(ax, left=40, right=40, bottom=15, top=15):
    ax.set_aspect("equal"); ax.axis("off")
    u0, v0 = P(BX0, BD0, -10); u1, v1 = P(BX1, BD1, FLOOR_Z[4] + 12)
    ax.set_xlim(u0 - left, u1 + right); ax.set_ylim(v0 - bottom, v1 + top)


def fit(fig, ax, title, caption, W=12.5, top_in=0.55, bottom_in=0.6):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ah = W * (y1 - y0) / (x1 - x0)
    Hf = ah + top_in + bottom_in
    fig.set_size_inches(W, Hf)
    fig.subplots_adjust(left=0, right=1, top=1 - top_in / Hf, bottom=bottom_in / Hf)
    fig.text(0.02, 1 - 0.12 / Hf, title, ha="left", va="top", fontsize=14)
    fig.text(0.5, 0.06 / Hf, caption, ha="center", va="bottom", fontsize=9, color=INK2)


def key(ax, items, step=24, fs=9.5, u=None):
    """Hand-drawn legend at the top of the drawing (left, or from u): ("fill"|"line"|"person", colour, text)."""
    (x0, _), (_, y1) = ax.get_xlim(), ax.get_ylim()
    u, v = (x0 + 12 if u is None else u), y1 - 14
    for kind, col, txt in items:
        if kind == "fill":
            ax.add_patch(mpatches.Rectangle((u, v - 6), 26, 12, facecolor=col, edgecolor=ROOM_FRONT, lw=0.6, zorder=50))
        elif kind == "line":
            ax.plot([u, u + 26], [v, v], color=col, lw=3, solid_capstyle="round", zorder=50)
        else:
            ax.add_patch(mpatches.Circle((u + 13, v + 6), 2.6, color=col, zorder=50))
            ax.add_patch(mpatches.FancyBboxPatch((u + 10.2, v - 8), 5.6, 11, boxstyle="round,pad=0,rounding_size=1.8", color=col, zorder=50))
        ax.text(u + 34, v, txt, ha="left", va="center", fontsize=fs, zorder=50)
        v -= step


def along(a, b, t):
    xa, ya = NODE_INFO[a][2:]; xb, yb = NODE_INFO[b][2:]
    return xa + t * (xb - xa), -(ya + t * (yb - ya))


def label(ax, xyz, text, side, dv=0, color=INK, fs=9.5):
    """Text left or right of the building, with a short leader to the point."""
    u, v = P(*xyz)
    if side == "left":
        tu = P(BX0, BD0, 0)[0] - 18 + (P(BX0, xyz[1], 0)[0] - P(BX0, BD0, 0)[0])
        ha = "right"
    else:
        tu = P(BX1, BD1, 0)[0] + 14
        ha = "left"
    ax.annotate(text, xy=(u, v), xytext=(tu, v + dv), ha=ha, va="center", fontsize=fs, color=color, zorder=40,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=2, shrinkB=1))


# ---------------------------------------------------------------- figure 1: the building and the nodes
def plot_setup():
    fig, ax = plt.subplots()
    building(ax, floor_labels="left")
    for stack in STACKS.values():               # the same place on every floor: a vertical column of nodes
        pts = [P(*node_xyz(n)) for n in sorted(stack, key=lambda n: NODE_INFO[n][0])]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C1, lw=0.9, ls=(0, (2, 2)), zorder=11, alpha=0.8)
    for f in (2, 3, 4):
        draw_nodes(ax, f)
    top = P(0, BD1, FLOOR_Z[4])[1]
    for n, txt, dx, dy in [(17, "西の階段・EV の前", -30, 40), (15, "中央の廊下（WC・EV の前）", 0, 75), (14, "北東の廊下（研究室側）", 0, 40),
                           (23, "東の端（研究室側）", 70, 80)]:
        u, v = P(*node_xyz(n))
        ax.annotate(txt, xy=(u, v + 6), xytext=(u + dx, top + dy), ha="center", va="bottom", fontsize=9.5, color=C1,
                    arrowprops=dict(arrowstyle="-", color=C1, lw=0.7), zorder=30)
    bot = P(0, BD0, FLOOR_Z[2])[1]
    for n, txt, dx in [(9, "教室 5251・5351・5451 の中", -40), (7, "東の階段・EV の前", 40)]:
        u, v = P(*node_xyz(n))
        ax.annotate(txt, xy=(u, v - 6), xytext=(u + dx, bot - 45), ha="center", va="top", fontsize=9.5, color=C1,
                    arrowprops=dict(arrowstyle="-", color=C1, lw=0.7), zorder=30)
    limits(ax, left=60, right=60, bottom=80, top=110)
    fit(fig, ax, "5 号館：ノードは各階の同じ 6 か所に置いてある（合計 18 台）", "○ の数字がノードの番号。青い点線は、真上・真下に並んでいるノード。灰色の部屋が教室で、"
             "形は設置図から目で読んだおおよそのもの。\nノードどうしが電波でやり取りし、受け取った電波の強さ（RSSI）を "
             "36 秒ごとに 1 週間（11/21〜27）記録した。ノードの組（リンク）は全部で 212 本。", W=11)
    save(fig, "fig_3d_setup")


# ---------------------------------------------------------------- figure 2: how it works, in a room
def plot_idea():
    Q = {"A": (0, 0), "B": (8, 0), "C": (-3.5, 3), "D": (-1.5, -3.5), "E": (10.5, 3.5), "F": (11.5, -3.5)}
    links = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "E"), ("B", "F")]
    k, ang, hz = 0.8, np.deg2rad(38), 1.1

    def pq(x, d, z):
        return x + k * d * np.cos(ang), k * d * np.sin(ang) + z

    def stand(ax, x, d, color=PERSON, s=1.25):
        u, v = pq(x, d, 0)
        ax.add_patch(mpatches.Ellipse((u, v), 0.9 * s, 0.25 * s, color="#d4d4d4", zorder=4))
        ax.add_patch(mpatches.Circle((u, v + 1.55 * s), 0.2 * s, color=color, zorder=9))
        ax.add_patch(mpatches.FancyBboxPatch((u - 0.24 * s, v + 0.05 * s), 0.48 * s, 1.25 * s,
                                             boxstyle="round,pad=0,rounding_size=0.15", color=color, zorder=9))

    def wavy(ax, p, q, color, z):
        p, q = np.array(p, float), np.array(q, float)
        s = np.linspace(0, 1, 300); v = q - p; nrm = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        n = max(3, int(np.linalg.norm(v) * 1.1))
        pts = p[None] + s[:, None] * v[None] + (0.14 * np.sin(2 * np.pi * n * s) * np.sin(np.pi * s))[:, None] * nrm[None]
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2.2, zorder=z, solid_capstyle="round")

    cases = [("① だれもいない", None, set(), "どの電波も安定して届く", INK2),
             ("② ノード A のすぐ横に人がいる", (-1.3, -0.4), {("A", "B"), ("A", "C"), ("A", "D")},
              "A から出る電波が全部乱れる\n→ 人は「A の近く」", INK),
             ("③ A と B の間に人がいる", (4.0, -0.4), {("A", "B")},
              "A–B の電波だけが乱れ、ほかは静か\n→ 人は「A と B の間」", INK)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    x0, x1, d0, d1 = -5.5, 13.5, -5.0, 5.0
    for ax, (title, who, bad, note_txt, col) in zip(axes, cases):
        ax.add_patch(mpatches.Polygon([pq(x0, d1, 0), pq(x1, d1, 0), pq(x1, d1, 2.6), pq(x0, d1, 2.6)], facecolor="#f7f7f7",
                                      edgecolor="#dddddd", lw=0.6, zorder=0.5))     # back wall
        ax.add_patch(mpatches.Polygon([pq(x0, d0, 0), pq(x0, d1, 0), pq(x0, d1, 2.6), pq(x0, d0, 2.6)], facecolor="#f2f2f2",
                                      edgecolor="#dddddd", lw=0.6, zorder=0.5))     # left wall
        ax.add_patch(mpatches.Polygon([pq(x0, d0, 0), pq(x1, d0, 0), pq(x1, d1, 0), pq(x0, d1, 0)], facecolor="#ebebeb",
                                      edgecolor="#c8c8c8", lw=0.8, zorder=1))
        order = sorted(Q, key=lambda n: -Q[n][1])
        for a, b in links:
            pa, pb = pq(*Q[a], hz), pq(*Q[b], hz)
            if (a, b) in bad:
                wavy(ax, pa, pb, C2, z=6)
            else:
                ax.plot(*zip(pa, pb), color="#a9a9a9", lw=1.8, zorder=5)
        for nm in order:
            x, d = Q[nm]
            u0, v0 = pq(x, d, 0); u, v = pq(x, d, hz)
            ax.add_patch(mpatches.Ellipse((u0, v0), 0.7, 0.2, color="#cfcfcf", zorder=6.5))
            ax.plot([u0, u], [v0, v], color=INK2, lw=1.4, zorder=7)
            ax.add_patch(mpatches.Circle((u, v), 0.45, facecolor="white", edgecolor=INK2, lw=1.1, zorder=8))
            ax.text(u, v, nm, ha="center", va="center", fontsize=10, zorder=8.5)
        if who:
            stand(ax, *who)
        ax.set_title(title, fontsize=12, loc="left")
        u, v = pq(0.5 * (x0 + x1), d0, 0)
        ax.text(u, v - 0.6, note_txt, ha="center", va="top", fontsize=10.5, color=col)
        ax.set_xlim(pq(x0, d0, 0)[0] - 0.3, pq(x1, d1, 0)[0] + 0.3); ax.set_ylim(v - 2.0, pq(0, d1, 2.8)[1])
        ax.set_aspect("equal"); ax.axis("off")
    fig.text(0.5, 0.01, "○ はノード（台の上に置いた無線機）。線は電波の通り道（リンク）。人がいると電波がさえぎられたり反射が"
             "変わったりして、受け取る強さ（RSSI）が揺れ、届かないことも増える（オレンジの波線）。\n"
             "1 本のリンクが乱れただけでは、人が「ノードのすぐ横」にいるのか「2 台の間」にいるのか分からない。"
             "そこで同じノードのほかのリンクと比べ、③ の形のときだけ「2 台の間に人がいる」とした。",
             ha="center", va="bottom", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.15, wspace=0.05)
    save(fig, "fig_3d_idea")


# ---------------------------------------------------------------- figures 3-4: where people were
def counts():
    lab = pd.read_csv(os.path.join(HERE, "t15_rooms.csv"))
    ncls = lab[lab.label == "class"].groupby("room").size().to_dict()          # out of 25 periods per room
    Sm = pd.read_csv(os.path.join(HERE, "t17_between_summary.csv"), index_col=0)
    return ncls, (lambda p, c, n: int(round(Sm.loc[p, c] * n)))


def crowd(ax, zk, f, pts, color=PERSON, s=0.62):
    x0, x1, d0, d1 = zone_xd(zk)
    for fx, fd in sorted(pts, key=lambda q: -q[1]):
        person(ax, x0 + fx * (x1 - x0), d0 + fd * (d1 - d0), FLOOR_Z[f], s=s, color=color)


def plot_class():
    ncls, cnt = counts()
    fig, ax = plt.subplots()
    fills = {(2, "X51"): ORANGE_FILL, (3, "X51"): ORANGE_FILL, (4, "X51"): "#fde6d8", (2, "X74"): ORANGE_FILL,
             (3, "LABS_E"): GREEN_FILL}
    building(ax, fills)
    link(ax, 6, 8, color=C2, lw=3, zorder=10, solid_capstyle="round")
    for p in ("11-12", "11-22"):
        link(ax, *map(int, p.split("-")), color=C3, lw=2.6, zorder=10, solid_capstyle="round")
    for f in (2, 3, 4):
        draw_nodes(ax, f)
    crowd(ax, "X51", 2, [(0.18, 0.3), (0.3, 0.15), (0.42, 0.3), (0.54, 0.15), (0.66, 0.3), (0.78, 0.15)])
    crowd(ax, "X51", 3, [(0.2, 0.25), (0.38, 0.15), (0.56, 0.25), (0.74, 0.15)])
    crowd(ax, "X51", 4, [(0.35, 0.2)], color="#9a9a9a")
    crowd(ax, "X74", 2, [(0.2, 0.2), (0.4, 0.3), (0.62, 0.15)])
    crowd(ax, "LABS_E", 3, [(0.3, 0.3), (0.55, 0.6), (0.8, 0.35)])
    L = lambda zk, f: (zone_xd(zk)[0], 0.5 * (zone_xd(zk)[2] + zone_xd(zk)[3]), FLOOR_Z[f] + 4)
    label(ax, L("X51", 2), f"5251：25 時限中 {ncls[5251]} で授業", "left", dv=-8)
    label(ax, L("X74", 2), f"5274 のあたり：25 時限中 {cnt('6-8', 'share_class_periods', 25)} で人がいる\n"
                           "（中にノードがないので、6–8 の線で判定）", "left", dv=12)
    label(ax, L("X51", 3), f"5351：25 時限中 {ncls[5351]} で授業", "left", dv=-8)
    label(ax, L("X51", 4), f"5451：25 時限中 {ncls[5451]} だけ授業", "left", dv=-8)
    x0, x1, d0, d1 = zone_xd("LABS_E")
    label(ax, (x1, 0.5 * (d0 + d1), FLOOR_Z[3] + 4), "東の研究室側：授業に関係なく、\n平日は夜まで人がいる", "right", dv=18)
    limits(ax, left=280, right=290, bottom=12, top=12)
    key(ax, u=P(BX1, BD1, 0)[0] + 12, items=[("fill", ORANGE_FILL, "授業をしていた教室"), ("fill", "#fde6d8", "ときどき授業"),
             ("fill", GREEN_FILL, "授業と関係なく人がいる"), ("line", C2, "判定に使った線（5274）"),
             ("person", PERSON, "人がいると推定した場所（人数ではない）")])
    fit(fig, ax, "授業中、人がいたところ（平日 11/23〜27 の 1〜5 限）",
        "5251・5351・5451 は教室の中のノードの揺れで、5274 は教室を通る線（6–8）で、研究室側は緑の線で判定した。"
        "数字は平日 5 日 × 5 時限＝25 時限のうちの数。時間割とはまだ照合していない。")
    save(fig, "fig_3d_class")


def plot_break():
    ncls, cnt = counts()
    fig, ax = plt.subplots()
    fills = {(f, "C_CORR"): BLUE_FILL for f in (2, 3, 4)}
    building(ax, fills)
    blue = {2: ["4-8", "7-8"], 3: ["13-22", "12-13"], 4: ["16-23", "16-24"]}
    for f, ps in blue.items():
        for p in ps:
            link(ax, *map(int, p.split("-")), color=C1, lw=2.8, zorder=10, solid_capstyle="round")
    for f in (2, 3, 4):
        draw_nodes(ax, f)
    for f in (2, 3, 4):
        crowd(ax, "C_CORR", f, [(0.2, 0.75), (0.5, 0.8), (0.8, 0.75)])
    walkers = {2: [(8, 4, 0.55), (8, 7, 0.6)], 3: [(13, 22, 0.3), (13, 12, 0.85)], 4: [(16, 24, 0.3), (16, 23, 0.85)]}
    for f, ws in walkers.items():
        for a, b, t in ws:
            x, d = along(a, b, t)
            person(ax, x, d - 6, FLOOR_Z[f], s=0.62)
    for f, (a, b), txt, anchor in [(3, (13, 22), f"5351・5361/5362 の南側から東の階段への線：\n休み時間 25 回中 {cnt('12-13', 'share_breaks', 25)}"
                                        f"〜{cnt('13-22', 'share_breaks', 25)}（授業中は {cnt('12-13', 'share_class_periods', 25)}"
                                        f"〜{cnt('13-22', 'share_class_periods', 25)} 時限だけ）", 12),
                           (4, (16, 23), f"5451・5461 の南側から東への線：\n休み時間 25 回中 {cnt('16-24', 'share_breaks', 25)}"
                                         f"〜{cnt('16-23', 'share_breaks', 25)}（授業中は {cnt('16-23', 'share_class_periods', 25)} 時限）", 23),
                           (2, (7, 8), f"中央の廊下から東の階段への線：\n休み時間 25 回中 {cnt('7-8', 'share_breaks', 25)}"
                                       f"（授業中は {cnt('7-8', 'share_class_periods', 25)} 時限）", 7)]:
        x, d = NODE_INFO[anchor][2], -NODE_INFO[anchor][3]
        label(ax, (x, d, FLOOR_Z[f] + 8), txt, "right", dv=-25)
    limits(ax, left=300, right=330, bottom=20, top=12)
    key(ax, [("fill", BLUE_FILL, "中央の廊下：休み時間は土日の約 3 倍揺れる"), ("line", C1, "休み時間にだけ「2 台の間に人がいる」となった線"),
             ("person", PERSON, "人が動いていると推定した場所（人数ではない）")])
    fit(fig, ax, "休み時間、人が動いたところ（授業と授業の間の 10 分）",
        "線の上のどこ（教室の中か、廊下か）かは分からない。教室を出入りする人や、階段へ向かう人を拾っていると考えられる。"
        "数字は平日 5 日 × 休み時間 5 回＝25 回のうちの数。")
    save(fig, "fig_3d_break")


if __name__ == "__main__":
    plot_setup()
    plot_idea()
    plot_class()
    plot_break()
