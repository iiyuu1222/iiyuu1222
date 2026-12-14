"""
t46: for every room in the reservation screens (13 rooms of floors 2-4; labs and other rooms not in the system are left
out), per period (1-6限) and day 11/21-27: the share of "reaction" among the windows of the links that pass over the
room (the links whose ellipse of t30 covers at least one cell of the room), and whether the room was booked.

The judgement is t37 as it is (T from the weekend daytime 9:00-18:40 of both days).
5271 多目的教室（イコバ）is taken to be the long room north of 5274 on 2F (N_ROOM, drawn as "ラウンジ" on the map):
the installation map labels it "(イコバ)".

Output: fig_sched_rooms_all (.png/.pdf), t46_rooms_all.csv, t46_rooms_all_numbers.txt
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
from t44_video_lines3d import name   # noqa: E402

OUT = os.path.join(HERE, "t46_rooms_all_numbers.txt")
LINES = []
ROOMS = {2: [("5241", "R_X41"), ("5242", "R_X42"), ("5251", "R_X51"), ("5261", "R_X61"), ("5262", "R_X62"),
             ("5271", "N_ROOM"), ("5274", "R_X74")],
         3: [("5341", "R_X41_3"), ("5342", "R_X42_3"), ("5351", "R_X51_3"), ("5374", "R_X74_3")],
         4: [("5441", "R_X41_4"), ("5451", "R_X51_4")]}
REACT = 0.20      # marked with a dot: 20 % or more of the windows of the period with reaction (weekend daytime: 2.7-2.8 % of pairs)


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def links_over(J, sid):
    shp = {r["id"]: r for f in M.FLOORS for r in M.shapes(f)}[sid]
    G = H.grid()
    f = min(shp["floors"])
    m = (G["floor"] == f) & (G["x"] >= shp["x0"]) & (G["x"] <= shp["x1"]) & (G["y"] >= shp["y0"]) & (G["y"] <= shp["y1"])
    W = H.weights(J["links"], dict(x=G["x"][m], y=G["y"][m], floor=G["floor"][m]))
    return np.where(W.any(1))[0], int(m.sum())


def table(J, Sc):
    rows, info = [], {}
    for f, rooms in ROOMS.items():
        for room, sid in rooms:
            cols, ncell = links_over(J, sid)
            info[room] = (cols, ncell)
            q = J["lab"][:, cols]
            re, ok = (q == 2).sum(1), (q >= 0).sum(1)
            note(f"[room] {f}F {room} ({sid}): {ncell} cells, {len(cols)} links pass over it: " +
                 ", ".join(f"{J['links'][i]}" for i in cols))
            for day in S.DAYS:
                for p, (a, b) in S.PERIODS.items():
                    w = S.in_period(J, day, p)
                    rows.append(dict(floor=f, room=room, day=day, period=p, links=len(cols),
                                     booked=round(S.booked(Sc, day, room, S.hm(a), S.hm(b)), 3),
                                     reaction_share=re[w].sum() / ok[w].sum() if ok[w].sum() else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "t46_rooms_all.csv"), index=False, float_format="%.4f")
    return R, info


def summary(R):
    R = R.assign(b=R.booked >= 0.5, hit=R.reaction_share >= REACT)
    we = R[R.day.isin(S.DAYS[:2]) & (R.period <= 5)]
    note(f"[weekend 1-5限] room-periods with >= {REACT:.0%}: {we.hit.mean():.3f} ({we.hit.sum()} of {len(we)})")
    cls = R[R.day.isin(S.CLASS_DAYS) & (R.period <= 5)]
    for room in R.room.unique():
        g = cls[cls.room == room]
        note(f"[class days 1-5限] {room}: booked {g.b.sum()} periods, mean {g[g.b].reaction_share.mean():.3f}, >= {REACT:.0%} in "
             f"{g[g.b].hit.sum()}; not booked {(~g.b).sum()}, mean {g[~g.b].reaction_share.mean():.3f}, >= {REACT:.0%} in {g[~g.b].hit.sum()}")


def figure(R, info):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from common import save
    M._font()
    cm = H.heat_cmap(vmax=0.6)
    slots = [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (2, 6), (3, 0), (3, 1), (3, 2), (3, 3), (4, 0), (4, 1)]
    pos = {}                                            # (row, col) on a 4 x 4 grid; 2F takes two rows
    for k, (f, i) in enumerate(slots):
        row = {2: 0, 3: 2, 4: 3}[f] + (i // 4 if f == 2 else 0)
        pos[ROOMS[f][i][0]] = (row, i % 4)
    fig = plt.figure(figsize=(18.5, 19.5))
    gs = fig.add_gridspec(4, 4, left=0.105, right=0.995, top=0.915, bottom=0.03, wspace=0.12, hspace=0.32)
    for f, rooms in ROOMS.items():
        for room, sid in rooms:
            r, c = pos[room]
            ax = fig.add_subplot(gs[r, c])
            g = R[R.room == room]
            Z = g.pivot(index="day", columns="period", values="reaction_share").loc[S.DAYS]
            B = g.pivot(index="day", columns="period", values="booked").loc[S.DAYS]
            ax.imshow(Z.values, cmap=cm, vmin=0, vmax=0.6, aspect="auto")
            for i in range(len(S.DAYS)):
                for j in range(6):
                    z = Z.values[i, j]
                    if np.isfinite(z):
                        ax.text(j, i, f"{z * 100:.0f}", ha="center", va="center", fontsize=9.5,
                                color="white" if z > 0.38 else "#222222")
                        if z >= REACT:                   # reacted: a dot in the upper right corner of the cell
                            ax.plot([j + 0.3], [i - 0.27], "o", ms=3.6, color="white" if z > 0.38 else "#111111", zorder=5)
                    if B.values[i, j] >= 0.5:
                        ax.add_patch(Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fill=False, ec="#111111", lw=2.0))
            ax.set_xticks(range(6))
            ax.set_xticklabels([f"{p}限" for p in S.PERIODS], fontsize=9)
            ax.set_yticks(range(len(S.DAYS)))
            if c == 0:
                ax.set_yticklabels([f"{d[5:].replace('-', '/')}（{S.DAYNAME[d]}）" for d in S.DAYS], fontsize=9)
            else:
                ax.set_yticklabels([])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            inside = {"5251": "　中にノード 9", "5351": "　中にノード 13", "5451": "　中にノード 16"}.get(room, "")
            label = "5271 多目的教室（イコバ）" if room == "5271" else room
            ax.set_title(f"{f}F {label}　上を通るリンク {len(info[room][0])} 本{inside}", fontsize=11, loc="left")
    for f, row in ((2, 0), (3, 2), (4, 3)):
        fig.text(0.004, 0.915 - (row + 0.5) * (0.885 / 4), f"{f} 階", fontsize=17, va="center")
    fig.text(0.01, 0.99, "教室の予定と「反応あり」：予約システムにある 2〜4 階の 13 部屋、11/21〜27", fontsize=17, va="top")
    fig.text(0.01, 0.968, "数字＝その時限の 10 分の窓で、その部屋の上を通るリンク（ノードとノードの間の電波）が「反応あり」だった割合（%）。"
             f"右上の点＝{REACT:.0%} 以上（反応した）。黒い枠＝授業・予約が入っていた時限（時限の半分以上）。", fontsize=11, va="top", color="#444444")
    fig.text(0.01, 0.951, "閾値 T は今までと同じ（土日の昼 9:00〜18:40 の揺れ）。土日の昼の 1〜5 限で 20 % 以上になったのは、部屋と時限の組の "
             f"{LINES_WE[0]}。5271 は地図の 2 階北側の長い部屋（地図では「ラウンジ」）とした。", fontsize=11, va="top", color="#444444")
    save(fig, "fig_sched_rooms_all")


LINES_WE = [""]


def main():
    J = H.judgement()
    Sc = S.schedule()
    R, info = table(J, Sc)
    summary(R)
    we = R[R.day.isin(S.DAYS[:2]) & (R.period <= 5)]
    LINES_WE[0] = f"{len(we)} のうち {int((we.reaction_share >= REACT).sum())}"
    figure(R, info)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
