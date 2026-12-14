"""
t49: demo video on the current map — only the node pairs that reacted are coloured (red), and the rooms with a class or
another booking at that time are coloured (yellow). Everything else stays grey.

Same judgement as before (t37, T from the weekend daytime 9:00-18:40). Per frame, for each node pair (both directions
together, as in t44): share of "reaction" among the windows of the frame and its neighbours (t44 pair_rates).
  red line  = the pair reacted: 20 % or more of those windows with reaction (width grows with the share up to 60 %)
  grey line = less than 20 %, or no data
  yellow room = a booking in t45_room_schedule.csv covers the time of the frame (the start of its 10-minute window)
Rooms are the 13 rooms of the reservation system on floors 2-4 (t46; 5271 = the long 2F room north of 5274).

Output (folder video/): v6_class_lines_1124.mp4 (11/24 7:00-21:00, 35 s), v6_class_lines_week.mp4 (11/21-27, 70 s),
still_class_lines_1124_1038.png; numbers t49_class_lines_numbers.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t29_map as M                       # noqa: E402
import t30_heat as H                      # noqa: E402
import t32_video as V                     # noqa: E402
import t44_video_lines3d as L4            # noqa: E402  (sets M.HZ = 205 as in the line videos)
import t45_schedule_check as S            # noqa: E402
from t46_rooms_all import ROOMS           # noqa: E402

OUT = os.path.join(HERE, "t49_class_lines_numbers.txt")
LINES = []
REACT = 0.20
RED = "#d62728"
ROOM_FILL, ROOM_EDGE = "#ffd54a", "#a16207"
BASE_COL = "#c3c9d2"


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def shapes_of_rooms():
    shp = {r["id"]: r for f in M.FLOORS for r in M.shapes(f)}
    return [(f, room, shp[sid]) for f, rooms in ROOMS.items() for room, sid in rooms]


class Panel:
    def __init__(self, ax, paths):
        import matplotlib.patches as mp
        from matplotlib.collections import LineCollection
        n0 = len(ax.patches)                       # the building as in t44 draw_base, floor labels as on the new map
        M.draw_3d(ax, names=False, mute=True, nodes=False, floor_labels=True, floor_fs=20, floor_at=(-182, 30))
        for ptc in ax.patches[n0:]:
            if ptc.get_facecolor()[0] > 0.9:
                ptc.set_facecolor("#eef1f5"); ptc.set_edgecolor("#b9c1cb")
        self.rooms = []
        for f, room, r in shapes_of_rooms():
            u, v = M.proj([r["x0"], r["x1"], r["x1"], r["x0"]], [r["y0"], r["y0"], r["y1"], r["y1"]], f)
            p = mp.Polygon(np.c_[u, v], closed=True, facecolor=ROOM_FILL, edgecolor=ROOM_EDGE, lw=1.3, alpha=0.9,
                           zorder=2 + f + 0.4, visible=False)
            ax.add_patch(p)
            cu, cv = M.proj((r["x0"] + r["x1"]) / 2, (r["y0"] + r["y1"]) / 2, f)
            t = ax.text(cu, cv, room, ha="center", va="center", fontsize=8, color="#5b3a00", zorder=2 + f + 0.5, visible=False)
            self.rooms.append((f, room, p, t))
        self.paths = paths
        ax.add_collection(LineCollection(paths, colors=BASE_COL, linewidths=0.6, zorder=12, capstyle="round"))
        self.lc = LineCollection([], zorder=14, capstyle="round", colors=RED)
        ax.add_collection(self.lc)
        M.draw_nodes_3d(ax, size=240, fs=9.5, zorder=30)
        ax.set_xlim(-262, 312)                      # cut to the building (as fig_lines3d_unreached)
        ax.set_ylim(M.proj(M.XLIM[0], M.YLIM[1], 2)[1] - 10, M.proj(M.XLIM[1], M.YLIM[0], 4)[1] + 14)

    def set(self, rates, booked_rooms):
        on = [p for p in np.argsort(np.nan_to_num(rates, nan=-1)) if np.isfinite(rates[p]) and rates[p] >= REACT]
        self.lc.set_segments([self.paths[p] for p in on])
        self.lc.set_linewidth([1.6 + 3.4 * min(rates[p] / 0.6, 1.0) for p in on])
        self.lc.set_color([RED] * len(on))
        for f, room, p, t in self.rooms:
            b = room in booked_rooms
            p.set_visible(b)
            t.set_visible(b)
        return len(on)


def booked_at(Sc, day, s):
    """room -> use, for the bookings covering the time s (seconds of the day) on that day"""
    m = Sc[(Sc.date == day) & (Sc.a <= s) & (Sc.b > s)]
    out = {}
    for r in m.itertuples():
        out.setdefault(r.room, r.use)
    return out


def frame_fig(paths, title, sub):
    import matplotlib.pyplot as plt
    import matplotlib.lines as ml
    import matplotlib.patches as mpa
    M._font()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=125)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.0, 0.0, 0.6, 0.9])
    pn = Panel(ax, paths)
    fig.text(0.012, 0.985, title, fontsize=15, va="top")
    fig.text(0.012, 0.945, sub, fontsize=8.8, va="top", color="#555555")
    x = 0.615
    T = {"day": fig.text(x, 0.93, "", fontsize=17, va="top", color="#222222"),
         "clock": fig.text(x, 0.885, "", fontsize=44, va="top", color="#111111"),
         "seg": fig.text(x, 0.775, "", fontsize=19, va="top"),
         "nreact": fig.text(x, 0.715, "", fontsize=12.5, va="top", color="#b91c1c"),
         "head": fig.text(x, 0.672, "", fontsize=11.5, va="top", color="#7a5200"),
         "rooms": fig.text(x, 0.638, "", fontsize=10.5, va="top", color="#333333", linespacing=1.35),
         "rooms2": fig.text(x + 0.19, 0.638, "", fontsize=10.5, va="top", color="#333333", linespacing=1.35)}
    # legend
    y = 0.405
    fig.lines.append(ml.Line2D([x, x + 0.035], [y, y], transform=fig.transFigure, color=RED, lw=3.5, solid_capstyle="round"))
    fig.text(x + 0.043, y, "赤い線＝反応した組（この 10 分で「反応あり」が 20 % 以上）", fontsize=9.2, va="center", color="#333333")
    y -= 0.032
    fig.lines.append(ml.Line2D([x, x + 0.035], [y, y], transform=fig.transFigure, color=BASE_COL, lw=1.2, solid_capstyle="round"))
    fig.text(x + 0.043, y, "灰色の細線＝反応なし・少し（20 % 未満）", fontsize=9.2, va="center", color="#333333")
    y -= 0.034
    fig.patches.append(mpa.Rectangle((x, y - 0.011), 0.035, 0.022, transform=fig.transFigure, facecolor=ROOM_FILL,
                                     edgecolor=ROOM_EDGE, lw=1.0))
    fig.text(x + 0.043, y, "黄色の部屋＝授業・予約が入っている部屋（施設予約）", fontsize=9.2, va="center", color="#333333")
    return fig, pn, T


def set_texts(T, day, s, n_on, booked):
    T["day"].set_text(V.DAYNAME[day])
    T["clock"].set_text(V.clock(s))
    lab, col = V.timetable_label(day, s)
    if day in H.WE and booked:                       # weekend, but a booking (11/21 afternoon): say so
        lab = "土日（予約あり）"
    T["seg"].set_text(lab); T["seg"].set_color(col)
    T["nreact"].set_text(f"反応した組：{n_on} 組（線のある 91 組のうち）")
    T["head"].set_text(f"授業・予約が入っている部屋：{len(booked)} 部屋" if booked else "授業・予約が入っている部屋：なし")
    items = sorted(booked.items())
    txt = [f"{room[1]}F {'5271 イコバ' if room == '5271' else room}　{use}" for room, use in items]
    T["rooms"].set_text("\n".join(txt[:7]))          # two columns of at most 7
    T["rooms2"].set_text("\n".join(txt[7:]))


def run(J, Sc, keys, cols, paths, idx, half, fps, out, title, sub, curve, still=None):
    import matplotlib.pyplot as plt
    R = L4.pair_rates(J, cols, idx, half)
    fig, pn, T = frame_fig(paths, title, sub)
    cur = curve(fig)
    wr = V.Writer(fig, out, fps)
    k_still = int(np.argmin(np.abs(J["sec"][idx] - V.hm("10:38")))) if still else -1
    n_list, both = [], []
    for k, i in enumerate(idx):
        day, s = J["d"][i], int(J["sec"][i])
        booked = booked_at(Sc, day, s)
        n_on = pn.set(R[:, k], booked)
        set_texts(T, day, s, n_on, booked)
        cur(J, i)
        wr.frame()
        n_list.append(n_on)
        both.append((day, s, n_on, len(booked)))
        if k == k_still:
            fig.savefig(still, dpi=125)
            note(f"[still] {day} {V.clock(s)}: reacting pairs {n_on}, booked rooms {sorted(booked)}")
    wr.close()
    plt.close(fig)
    note(f"[video] {out}: {len(idx)} frames, reacting pairs per frame: median {np.median(n_list):.0f}, max {max(n_list)}")
    return both


def main(which):
    import matplotlib.pyplot as plt  # noqa: F401
    J = H.judgement()
    Sc = S.schedule()
    keys, cols = L4.pairs_of(J)
    paths = [L4.path(a, b)[0] for a, b in keys]
    os.makedirs(V.OUTDIR, exist_ok=True)
    if "day" in which:
        day, t0, t1 = "2026-11-24", "07:00", "21:00"
        sel = np.where((J["d"] == day) & (J["sec"] >= V.hm(t0)) & (J["sec"] < V.hm(t1)))[0]
        idx = sel[::2]
        dm = J["d"] == day
        cs, csec = V.curve(J, dm, 2), J["sec"][dm]

        def curve(fig):
            cx = L4.curve_axes(fig, [0.63, 0.075, 0.345, 0.2])
            V.shade_periods(cx, lambda d_, s_: s_ / 3600, [day], 1)
            cx.plot(csec / 3600, cs * 100, color="#c2410c", lw=1.2)
            cx.set_xlim(V.hm(t0) / 3600, V.hm(t1) / 3600); cx.set_ylim(0, 45)
            hrs = range(7, 22, 2)
            cx.set_xticks(list(hrs)); cx.set_xticklabels([f"{h}時" for h in hrs], fontsize=8.5)
            cx.set_title("建物全体で「反応あり」の割合（%）　薄茶の帯＝授業の時間", fontsize=9.5, loc="left", color="#333333")
            ln = cx.axvline(0, color="#111111", lw=1.2)
            return lambda J_, i: ln.set_xdata([J_["sec"][i] / 3600] * 2)
        res = run(J, Sc, keys, cols, paths, idx, 2, 20, os.path.join(V.OUTDIR, "v6_class_lines_1124.mp4"),
                  "反応した組と、授業・予約が入っている部屋（11/24 火、5 号館 2〜4 階）",
                  "赤い線＝反応した 2 台のノードの組。黄色＝その時間に授業・予約が入っている部屋（施設予約システム）。"
                  "同じ場所の上下の階のノードは縦に並ぶ。", curve,
                  still=os.path.join(V.OUTDIR, "still_class_lines_1124_1038.png"))
        summary(res, "day 11/24")
    if "week" in which:
        idx = np.arange(0, len(J["d"]), 10)
        days = H.WE + H.CLS
        xd = lambda d_, s_: days.index(d_) + s_ / 86400
        xs = np.array([xd(d, s) for d, s in zip(J["d"], J["sec"])])
        cs = V.curve(J, np.ones(len(J["d"]), bool), 5)

        def curve(fig):
            cx = L4.curve_axes(fig, [0.63, 0.075, 0.345, 0.2])
            for k, d in enumerate(days):
                if d in H.WE:
                    cx.axvspan(k, k + 1, color="#f1f1f1", lw=0, zorder=0)
            V.shade_periods(cx, xd, days, 1)
            cx.plot(xs, cs * 100, color="#c2410c", lw=0.6)
            cx.set_xlim(0, 7); cx.set_ylim(0, 40)
            cx.set_xticks(np.arange(7) + 0.5); cx.set_xticklabels(["土", "日", "月", "火", "水", "木", "金"], fontsize=9)
            cx.tick_params(axis="x", length=0)
            for k in range(1, 7):
                cx.axvline(k, color="#cccccc", lw=0.6)
            cx.set_title("建物全体で「反応あり」の割合（%）　灰色＝土日、薄茶＝授業の時間", fontsize=9.5, loc="left")
            ln = cx.axvline(0, color="#111111", lw=1.2)
            return lambda J_, i: ln.set_xdata([xs[i]] * 2)
        res = run(J, Sc, keys, cols, paths, idx, 5, 24, os.path.join(V.OUTDIR, "v6_class_lines_week.mp4"),
                  "1 週間を早送り：反応した組と、授業・予約が入っている部屋（11/21〜27）",
                  "赤い線＝反応した 2 台のノードの組。黄色＝その時間に授業・予約が入っている部屋（施設予約システム）。1 コマ＝6 分。",
                  curve)
        summary(res, "week")
    tag = "" if set(which) == {"day", "week"} else "_" + "_".join(which)
    open(OUT.replace(".txt", f"{tag}.txt"), "w", encoding="utf-8").write("\n".join(LINES) + "\n")


def summary(res, name):
    import pandas as pd
    D = pd.DataFrame(res, columns=["day", "sec", "n_on", "n_booked"])
    day_ = (D.sec >= V.hm("09:00")) & (D.sec < V.hm("18:40"))
    for d, g in D[day_].groupby("day"):
        b, nb = g[g.n_booked > 0], g[g.n_booked == 0]
        note(f"[{name}] {d} 9:00-18:40: frames with a booking {len(b)} (reacting pairs mean {b.n_on.mean() if len(b) else float('nan'):.1f}), "
             f"without {len(nb)} (mean {nb.n_on.mean() if len(nb) else float('nan'):.1f})")


if __name__ == "__main__":
    main(sys.argv[1:] or ["day", "week"])
