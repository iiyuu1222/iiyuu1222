"""
t50: demo videos with nothing but the drawing, the date and the time (no title, caption, legend, list or curve).

All on the current map, floors 2-4 seen obliquely from above (as t44/t48/t49), same judgement (t37, T from the
weekend daytime). Three kinds, each for 11/24 7:00-21:00 (1 frame = 72 s, 20 fps, 35 s) and for the week 11/21-27
(1 frame = 6 min, 24 fps, 70 s):
  lines        : every node pair as a line, coloured and thickened by its share of "reaction" windows (as t44 v4/v5)
  class_lines  : only the pairs that reacted (>= 20 %) in red, rooms with a booking at that time in yellow (as t49 v6)
  heat3d       : the heat map of t30 (cells of 0.64 m, share of reacting links over the cell) on the oblique view;
                 cells passed by fewer than 3 links stay grey (as the plan videos v1-v3)
Smoothing as before: the frame and its neighbours, 2 windows each side for the day, 5 for the week.

Output: video/demo/{lines,class_lines,heat3d}_{1124,week}.mp4, numbers t50_demo_numbers.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t29_map as M                       # noqa: E402
import t30_heat as H                      # noqa: E402
import t32_video as V                     # noqa: E402
import t44_video_lines3d as L4            # noqa: E402  (sets M.HZ = 205)
import t45_schedule_check as S            # noqa: E402
import t49_video_class_lines as C9        # noqa: E402

OUT_DIR = os.path.join(V.OUTDIR, "demo")
OUT = os.path.join(HERE, "t50_demo_numbers.txt")
LINES = []
U_LO, U_HI = -262, 312


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def base_fig():
    """the figure: the oblique building on the left, the date and the time on the right"""
    import matplotlib.pyplot as plt
    M._font()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=125)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.0, 0.63, 1.0])
    n0 = len(ax.patches)
    M.draw_3d(ax, names=False, mute=True, nodes=False, floor_labels=True, floor_fs=20, floor_at=(-182, 30))
    for ptc in ax.patches[n0:]:
        if ptc.get_facecolor()[0] > 0.9:
            ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
    ax.set_xlim(U_LO, U_HI)
    ax.set_ylim(M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10, M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14)
    ax.set_aspect("equal"); ax.axis("off")
    T = {"day": fig.text(0.67, 0.80, "", fontsize=30, va="top", color="#222222"),
         "clock": fig.text(0.67, 0.68, "", fontsize=80, va="top", color="#111111")}
    return fig, ax, T


def set_time(T, day, s):
    T["day"].set_text(V.DAYNAME[day])
    T["clock"].set_text(V.clock(s))


def frames(J, which):
    if which == "1124":
        sel = np.where((J["d"] == "2026-11-24") & (J["sec"] >= V.hm("07:00")) & (J["sec"] < V.hm("21:00")))[0]
        return sel[::2], 2, 20
    return np.arange(0, len(J["d"]), 10), 5, 24


# ------------------------------------------------------------------ lines (as v4/v5)
def video_lines(J, keys, cols, paths, which):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    idx, half, fps = frames(J, which)
    R = L4.pair_rates(J, cols, idx, half)
    fig, ax, T = base_fig()
    ax.add_collection(LineCollection(paths, colors=L4.BASE_COL, linewidths=L4.BASE_LW, zorder=12, capstyle="round"))
    lc = LineCollection([], zorder=14, capstyle="round")
    ax.add_collection(lc)
    M.draw_nodes_3d(ax, size=240, fs=9.5, zorder=30)
    out = os.path.join(OUT_DIR, f"lines_{which}.mp4")
    wr = V.Writer(fig, out, fps)
    for k, i in enumerate(idx):
        col, lw, order = L4.styles(R[:, k])
        lc.set_segments([paths[p] for p in order]); lc.set_color(col[order]); lc.set_linewidth(lw[order])
        set_time(T, J["d"][i], J["sec"][i])
        wr.frame()
    wr.close(); plt.close(fig)
    note(f"[video] {out}: {len(idx)} frames, {fps} fps")


# ------------------------------------------------------------------ reacting pairs + booked rooms (as v6)
def video_class(J, Sc, keys, cols, paths, which):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mp
    from matplotlib.collections import LineCollection
    idx, half, fps = frames(J, which)
    R = L4.pair_rates(J, cols, idx, half)
    fig, ax, T = base_fig()
    rooms = []
    for f, room, r in C9.shapes_of_rooms():
        u, v = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
        p = mp.Polygon(np.c_[u, v], closed=True, facecolor=C9.ROOM_FILL, edgecolor=C9.ROOM_EDGE, lw=1.3, alpha=0.9,
                       zorder=2 + f + 0.4, visible=False)
        ax.add_patch(p)
        cu, cv = M.proj((r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2, f)
        t = ax.text(cu, cv, room, ha="center", va="center", fontsize=8, color="#5b3a00", zorder=2 + f + 0.5, visible=False)
        rooms.append((room, p, t))
    ax.add_collection(LineCollection(paths, colors=C9.BASE_COL, linewidths=0.6, zorder=12, capstyle="round"))
    lc = LineCollection([], zorder=14, capstyle="round", colors=C9.RED)
    ax.add_collection(lc)
    M.draw_nodes_3d(ax, size=240, fs=9.5, zorder=30)
    out = os.path.join(OUT_DIR, f"class_lines_{which}.mp4")
    wr = V.Writer(fig, out, fps)
    for k, i in enumerate(idx):
        rates = R[:, k]
        on = [p for p in np.argsort(np.nan_to_num(rates, nan=-1)) if np.isfinite(rates[p]) and rates[p] >= C9.REACT]
        lc.set_segments([paths[p] for p in on])
        lc.set_linewidth([1.6 + 3.4 * min(rates[p] / 0.6, 1.0) for p in on]); lc.set_color([C9.RED] * len(on))
        booked = C9.booked_at(Sc, J["d"][i], int(J["sec"][i]))
        for room, p, t in rooms:
            p.set_visible(room in booked); t.set_visible(room in booked)
        set_time(T, J["d"][i], J["sec"][i])
        wr.frame()
    wr.close(); plt.close(fig)
    note(f"[video] {out}: {len(idx)} frames, {fps} fps")


# ------------------------------------------------------------------ heat map on the oblique view
def floor_transform(ax, f):
    """plan (x, y) of floor f -> drawing (u, v), the same affine map as t29_map.proj"""
    from matplotlib.transforms import Affine2D
    a, b = M.SK
    return Affine2D(np.array([[1.0, -a, 0.0], [0.0, -b, (f - 2) * M.HZ], [0.0, 0.0, 1.0]])) + ax.transData


def video_heat3d(J, G, W, which):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    idx, half, fps = frames(J, which)
    heat, _ = V.series(J, W, idx, half)
    cover = V.cover(G, W)
    fig, ax, T = base_fig()
    cm = H.heat_cmap(V.VMAX)
    ims = []
    for f in M.FLOORS:
        tr = floor_transform(ax, f)
        unc = np.full((len(G["ys"]), len(G["xs"])), np.nan)
        m = G["floor"] == f
        miss = ~np.isfinite(cover[m])
        unc[G["iy"][m][miss], G["ix"][m][miss]] = 1
        ax.imshow(unc, extent=H.extent(G), cmap=ListedColormap([H.UNKNOWN_COLOR]), alpha=0.55, interpolation="nearest",
                  zorder=2 + f + 0.3, transform=tr)
        im = ax.imshow(H.to_image(G, np.full(len(G["x"]), np.nan), f), extent=H.extent(G), cmap=cm, vmin=0, vmax=V.VMAX,
                       interpolation="nearest", zorder=2 + f + 0.5, transform=tr)
        ims.append((f, im))
    M.draw_nodes_3d(ax, size=240, fs=9.5, zorder=30)
    ax.set_xlim(U_LO, U_HI)
    out = os.path.join(OUT_DIR, f"heat3d_{which}.mp4")
    wr = V.Writer(fig, out, fps)
    for k, i in enumerate(idx):
        h = heat[:, k]
        for f, im in ims:
            im.set_data(H.to_image(G, h, f))
        set_time(T, J["d"][i], J["sec"][i])
        wr.frame()
        if which == "1124" and k == int(np.argmin(np.abs(J["sec"][idx] - V.hm("10:38")))):
            fig.savefig(os.path.join(OUT_DIR, "still_heat3d_1124_1038.png"), dpi=125)
    wr.close(); plt.close(fig)
    note(f"[video] {out}: {len(idx)} frames, {fps} fps")


def main(which):
    os.makedirs(OUT_DIR, exist_ok=True)
    J, G, W = H.setup()
    Sc = S.schedule()
    keys, cols = L4.pairs_of(J)
    paths = [L4.path(a, b)[0] for a, b in keys]
    for span in ("1124", "week"):
        if "lines" in which:
            video_lines(J, keys, cols, paths, span)
        if "class" in which:
            video_class(J, Sc, keys, cols, paths, span)
        if "heat" in which:
            video_heat3d(J, G, W, span)
    tag = "" if set(which) == {"lines", "class", "heat"} else "_" + "_".join(which)
    open(OUT.replace(".txt", f"{tag}.txt"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["lines", "class", "heat"])
