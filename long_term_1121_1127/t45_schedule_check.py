"""
t45: compare the judgement (t37, T from weekend daytime) with the real room schedule of 2026-11-21 .. 11-27.

Input
  t45_room_schedule.csv   the rooms of floors 2-4 in the facility reservation screens the user gave (2026-12-14):
                          date, room, start, end, colour of the entry (水色 = class, 濃い青 = confirmed reservation,
                          橙 / 黄 = other colours of class entries; their meaning is not known), use. No course titles.
                          Rooms 5361/5362 and 5461/5462 are not in the reservation system; 5541/5542 (5F) are left out.

What it does
  1. Rooms with a node inside (5251: 9, 5351: 13, 5451: 16): share of "reaction" among the windows of all links that
     start or end at that node, per period (1-6限) and day, against whether the room was booked (>= half the period).
  2. All 12 scheduled rooms whose shape is on the map: the map value (t30 way: links whose ellipse covers the cell,
     reaction / with data, cells with >= 3 links) averaged over the room, per period and day; booked vs not booked,
     compared within the same room and period (so the time of day does not decide it).
  3. Saturday 11/21: 5241 class 13:20-16:50 and a club in 5341/5342 12:30-17:30 lie inside the weekend daytime that
     makes T. T made again without the Saturday windows that overlap 12:30-17:30, and what that changes.

Output
  t45_schedule_numbers.txt, t45_room_periods.csv, fig_sched_rooms (3 rooms with a node), fig_sched_map (12 rooms)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t29_map as M          # noqa: E402
import t30_heat as H         # noqa: E402

OUT = os.path.join(HERE, "t45_schedule_numbers.txt")
LINES = []
DAYS = ["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27"]
CLASS_DAYS = DAYS[2:]
DAYNAME = {"2026-11-21": "土", "2026-11-22": "日", "2026-11-23": "月・祝", "2026-11-24": "火", "2026-11-25": "水",
           "2026-11-26": "木", "2026-11-27": "金"}
PERIODS = {1: ("09:00", "10:40"), 2: ("10:50", "12:30"), 3: ("13:20", "15:00"), 4: ("15:10", "16:50"),
           5: ("17:00", "18:40"), 6: ("18:50", "20:30")}
WIN = 16 * 36                                     # a window of 17 samples covers [start, start + 576 s]
NODE_ROOMS = [("5251", 9), ("5351", 13), ("5451", 16)]
ROOM_SHAPES = {"5241": "R_X41", "5242": "R_X42", "5251": "R_X51", "5261": "R_X61", "5262": "R_X62", "5274": "R_X74",
               "5341": "R_X41_3", "5342": "R_X42_3", "5351": "R_X51_3", "5374": "R_X74_3",
               "5441": "R_X41_4", "5451": "R_X51_4"}


def note(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def hm(s):
    return int(s[:2]) * 3600 + int(s[3:5]) * 60


def schedule():
    S = pd.read_csv(os.path.join(HERE, "t45_room_schedule.csv"), dtype=str)
    S["a"] = S.start.map(hm)
    S["b"] = S.end.map(hm)
    return S


def booked(S, day, room, a, b):
    """share of [a, b] covered by bookings of the room on that day"""
    m = S[(S.date == day) & (S.room == room)]
    return sum(max(0, min(b, r.b) - max(a, r.a)) for r in m.itertuples()) / (b - a)


def in_period(J, day, p):
    a, b = map(hm, PERIODS[p])
    return (J["d"] == day) & (J["sec"] >= a) & (J["sec"] + WIN <= b)


def node_rate(J, n):
    """per window: reaction / with data over the links that start or end at node n"""
    cols = [i for i, l in enumerate(J["links"]) if n in map(int, str(l).split("-"))]
    q = J["lab"][:, cols]
    return (q == 2).sum(1).astype(float), (q >= 0).sum(1).astype(float), len(cols)


def room_value(J, sid):
    """per window: the map value averaged over the cells of the shape (cells with >= MIN_LINKS links with data)"""
    shp = {r["id"]: r for f in M.FLOORS for r in M.shapes(f)}[sid]
    G = H.grid()
    f = min(shp["floors"])
    m = (G["floor"] == f) & (G["x"] >= shp["x0"]) & (G["x"] <= shp["x1"]) & (G["y"] >= shp["y0"]) & (G["y"] <= shp["y1"])
    W = H.weights(J["links"], dict(x=G["x"][m], y=G["y"][m], floor=G["floor"][m])).astype(np.float32)
    lab = J["lab"]
    num, den = (lab == 2).astype(np.float32) @ W, (lab >= 0).astype(np.float32) @ W
    import warnings
    val = np.where(den >= H.MIN_LINKS, num / np.maximum(den, 1), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # windows where no cell of the room has 3 links with data
        v = np.nanmean(val, axis=1)
    return v, int(m.sum()), int((W.sum(1) > 0).sum())


def table(J, S):
    rows = []
    rates = {room: node_rate(J, n) for room, n in NODE_ROOMS}
    vals = {}
    for room, sid in ROOM_SHAPES.items():
        vals[room] = room_value(J, sid)
        room_links[room] = vals[room][2]
        note(f"[room] {room} ({sid}): {vals[room][1]} cells, {vals[room][2]} links pass over it")
    for room in ROOM_SHAPES:
        for day in DAYS:
            for p, (a, b) in PERIODS.items():
                w = in_period(J, day, p)
                r = dict(room=room, day=day, period=p, booked=round(booked(S, day, room, hm(a), hm(b)), 3), windows=int(w.sum()))
                v = vals[room][0][w]
                r["map_value"] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                if room in rates:
                    re, ok, nl = rates[room]
                    r["node_links_rate"] = re[w].sum() / max(ok[w].sum(), 1)
                rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "t45_room_periods.csv"), index=False, float_format="%.4f")
    return R


def compare(R):
    R = R.copy()
    R["b"] = R.booked >= 0.5
    cls = R[R.day.isin(CLASS_DAYS) & (R.period <= 5)]
    for room, n in NODE_ROOMS:
        g = cls[cls.room == room]
        note(f"[node {n} in {room}] class days 1-5限: booked {g.b.sum()} periods, mean {g[g.b].node_links_rate.mean():.3f}; "
             f"not booked {(~g.b).sum()}, mean {g[~g.b].node_links_rate.mean():.3f}")
        for p in range(1, 6):
            h = g[g.period == p]
            if h.b.any() and (~h.b).any():
                note(f"    {p}限: booked " + ", ".join(f"{d[5:]} {x:.3f}" for d, x in zip(h[h.b].day, h[h.b].node_links_rate)) +
                     " | not booked " + ", ".join(f"{d[5:]} {x:.3f}" for d, x in zip(h[~h.b].day, h[~h.b].node_links_rate)))
        we = R[(R.room == room) & R.day.isin(DAYS[:2]) & (R.period <= 5)]
        note(f"    weekend 1-5限 mean {we.node_links_rate.mean():.3f}")
    # same room and period: is a booked period higher than a period without booking?
    pairs, per_room = [], []
    for (room, p), g in cls.groupby(["room", "period"]):
        o, e = g[g.b].map_value.dropna(), g[~g.b].map_value.dropna()
        if len(o) and len(e):
            s = [1.0 if x > y else 0.5 if x == y else 0.0 for x in o for y in e]
            pairs += s
            per_room.append((room, len(s), np.mean(s)))
    note(f"[map value] same room and period, booked vs not booked (class days 1-5限): {len(pairs)} pairs, "
         f"P(booked higher) = {np.mean(pairs):.3f}")
    for room in ROOM_SHAPES:
        q = [x for x in per_room if x[0] == room]
        if q:
            n = sum(x[1] for x in q)
            note(f"    {room}: {n} pairs, P = {sum(x[1] * x[2] for x in q) / n:.3f}")
    for room in ROOM_SHAPES:
        g = cls[cls.room == room]
        note(f"[map value] {room}: booked mean {g[g.b].map_value.mean():.3f} ({g.b.sum()}), "
             f"not booked {g[~g.b].map_value.mean():.3f} ({(~g.b).sum()}), whole week max of the period means {R[R.room == room].map_value.max():.3f}")
    return cls


def saturday(J):
    d, sec, V, T = J["d"], J["sec"], J["v"].astype(float), J["T"].astype(float)
    links = list(J["links"])
    ref = J["ref_2026-11-21"] | J["ref_2026-11-22"]
    T0 = np.nanpercentile(V[ref], 99, axis=0)
    sat = (d == "2026-11-21") & (sec + WIN > hm("12:30")) & (sec < hm("17:30"))
    TA = np.nanpercentile(V[ref & ~sat], 99, axis=0)
    r = TA / T
    note(f"[saturday] T reproduced from the cache: {np.allclose(T0, T, atol=1e-4)}; reference windows {ref.sum()} -> "
         f"{(ref & ~sat).sum()} without the Saturday windows overlapping 12:30-17:30")
    note(f"[saturday] T without them / T: median {np.median(r):.3f}; lower by > 10 %: {(r < 0.9).sum()} links, > 20 %: {(r < 0.8).sum()}, "
         f"higher by > 10 %: {(r > 1.1).sum()}")
    o = np.argsort(r)[:10]
    note("[saturday] most lowered: " + "; ".join(f"{links[i]} {T[i]:.2f}->{TA[i]:.2f} dB" for i in o))

    def share(m, Tv):
        x = V[m]
        ok = np.isfinite(x)
        return ((x > 1.1 * Tv[None, :]) & ok).sum() / ok.sum()
    for day in DAYS[:2]:
        m = (d == day) & (sec >= hm("12:30")) & (sec + WIN <= hm("17:30"))
        q = J["lab"][m]
        note(f"[saturday] {day} 12:30-17:30 reaction share as judged (T without that day): {(q == 2).sum() / (q >= 0).sum():.4f}")
    cls = np.isin(d, CLASS_DAYS)
    dayt = cls & (sec >= hm("09:00")) & (sec + WIN <= hm("18:40"))
    night = cls & ((sec >= hm("20:30")) | (sec < hm("06:00")))
    note(f"[saturday] class days 9:00-18:40 reaction share: with T {share(dayt, T):.4f}, with T without Saturday afternoon {share(dayt, TA):.4f}")
    note(f"[saturday] class-day nights 20:30-6:00: with T {share(night, T):.4f}, without {share(night, TA):.4f}")


def fig_rooms(R):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from common import save
    M._font()
    cm = H.heat_cmap(vmax=0.6)
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.6))
    for ax, (room, n) in zip(axs, NODE_ROOMS):
        g = R[R.room == room]
        Z = g.pivot(index="day", columns="period", values="node_links_rate").loc[DAYS]
        B = g.pivot(index="day", columns="period", values="booked").loc[DAYS]
        ax.imshow(Z.values, cmap=cm, vmin=0, vmax=0.6, aspect="auto")
        for i in range(len(DAYS)):
            for j in range(6):
                z = Z.values[i, j]
                ax.text(j, i, f"{z * 100:.0f}", ha="center", va="center", fontsize=10.5,
                        color="white" if z > 0.38 else "#222222")
                if B.values[i, j] >= 0.5:
                    ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec="#111111", lw=2.2))
        ax.set_xticks(range(6))
        ax.set_xticklabels([f"{p}限" for p in PERIODS], fontsize=10)
        ax.set_yticks(range(len(DAYS)))
        ax.set_yticklabels([f"{d[5:].replace('-', '/')}（{DAYNAME[d]}）" for d in DAYS], fontsize=10)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"教室 {room}（中にノード {n}）", fontsize=12.5, loc="left")
    fig.text(0.01, 0.985, "教室の予定と「反応あり」：中にノードがある 3 つの教室", fontsize=15, va="top")
    fig.text(0.01, 0.935, "数字＝その時限の 10 分の窓のうち、そのノードにつながるリンク（2 方向とも）が「反応あり」だった割合（%）。"
             "黒い枠＝施設予約で授業・予約が入っていた時限（時限の半分以上）。", fontsize=10, va="top", color="#555555")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.06, wspace=0.32)
    save(fig, "fig_sched_rooms")


def fig_map(R, cls):
    import matplotlib.pyplot as plt
    from common import save
    M._font()
    rooms = list(ROOM_SHAPES)
    nl = {room: room_links[room] for room in rooms}
    ob, ne, npd = [], [], []
    for r in rooms:                                   # only the periods that have days with and without a booking,
        o, e = [], []                                 # each period counted once: the time of day is the same on both sides
        for p in range(1, 6):
            g = cls[(cls.room == r) & (cls.period == p)]
            if g.b.any() and (~g.b).any():
                o.append(g[g.b].map_value.mean())
                e.append(g[~g.b].map_value.mean())
        ob.append(np.nanmean(o) * 100)
        ne.append(np.nanmean(e) * 100)
        npd.append(len(o))
        note(f"[map value, same periods] {r}: {len(o)} periods, booked {ob[-1]:.1f} %, not booked {ne[-1]:.1f} %")
    x = np.arange(len(rooms))
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.bar(x - 0.2, ob, 0.38, color="#c2410c", label="授業・予約あり")
    ax.bar(x + 0.2, ne, 0.38, color="#a7b0ba", label="なし")
    for i, r in enumerate(rooms):
        ax.text(i, max(ob[i], ne[i]) + 0.6, f"{nl[r]} 本\n{npd[i]} 時限", ha="center", va="bottom", fontsize=9, color="#444444",
                linespacing=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(rooms, fontsize=10.5)
    ax.set_ylabel("地図の値（%）", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    fig.text(0.01, 0.98, "地図の色（教室の上のマスの平均）と、授業・予約の有無：授業日 11/23〜27、同じ時限どうしで比べた", fontsize=14, va="top")
    fig.text(0.01, 0.925, "予約のある日とない日の両方がある時限（1〜5 限）だけを使い、時限ごとの平均をさらに平均した。"
             "棒の上＝その教室の上を通るリンクの本数と、比べた時限の数。北側の教室（x241・x242）はいつもほぼ 0 %。",
             fontsize=10, va="top", color="#555555")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.08)
    save(fig, "fig_sched_map")


room_links = {}


def main():
    J = H.judgement()
    S = schedule()
    note(f"[schedule] {len(S)} bookings, rooms {sorted(S.room.unique())}; colours " +
         ", ".join(f"{k} {v}" for k, v in S.color.value_counts().items()) + "; uses " +
         ", ".join(f"{k} {v}" for k, v in S.use.value_counts().items()))
    R = table(J, S)
    cls = compare(R)
    saturday(J)
    fig_rooms(R)
    fig_map(R, cls)
    open(OUT, "w", encoding="utf-8").write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
