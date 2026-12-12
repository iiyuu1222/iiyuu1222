# -*- coding: utf-8 -*-
"""
Task 18: where are people over the WHOLE day (0:00-24:00), not only in the five class periods.  RSSI only.

Per 10-min window:
  - each of the 18 node places: the node term of t15 (every link's fluctuation, log2 of x weekend daytime, split into one term
    per node and a rest per link; ridge, lambda 1). 2**term = "how many times the weekend the links of this node fluctuate".
  - 2F room 5274 (no node inside): the reception score of the line 6-8 (t17; share of 8->6 packets lost beyond what the
    other links of nodes 8 and 6 lose, relative to the weekday evening).
Averaged per time of day over: weekdays 11/24-27, 11/23 (holiday with classes), and the weekend 11/21-22.

"People there" mark in the 3-D snapshots: the weekday mean at that time is above the highest value the same place reached at
ANY time of the weekend mean (0-24 h). The weekend mean has 2 days, the weekday mean 4, so this is on the strict side.

Outputs: t18_day_where.csv (every day and window), t18_day_where_mean.csv (means per time of day),
         fig_day_where.(pdf|png) (weekdays / 11/23 / weekend), fig_day_where_days.(pdf|png) (each day),
         fig_3d_day.(pdf|png) (3-D snapshots of a weekday at 9 times)
"""
import warnings
from t17_explain3d import *
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

warnings.filterwarnings("ignore")

ORDER = [17, 16, 15, 14, 24, 23, 18, 13, 11, 10, 22, 12, 6, 9, 8, 4, 7, 3]     # 4F, 3F, 2F; west -> east
PLACE_JA = {"W": "西の階段・EV 前", "CL": "教室の中", "C": "中央の廊下", "NE": "北東の廊下", "EV": "東の階段・EV 前", "E": "東端（研究室）"}
CL_NAME = {2: "5251", 3: "5351", 4: "5451"}
ZONE_OF = {"W": "W_HALL", "CL": "X51", "C": "C_CORR", "NE": "NE", "EV": "EV_E", "E": "LABS_E"}
LINE = "6-8"                                    # the line through 5274
VMAX = np.log2(2.5)
NORM_B, NORM_O = Normalize(0, VMAX), Normalize(0, 0.8)
ORANGE = LinearSegmentedColormap.from_list("seq_orange", ["#ffffff", "#fde0cf", "#f9b48d", "#f47230", "#c5510f", "#8a3608"])
GROUPS = [("平日（11/24〜27 の平均）", WEEKDAY), ("11/23（祝日。授業はあった）", HOLIDAY), ("土日（11/21・22 の平均）", WEEKEND)]
SNAP = [("07:30", "朝 7:30（授業の前）"), ("08:50", "8:50（1 限の直前）"), ("10:00", "10:00（1 限の途中）"),
        ("10:40", "10:40（1・2 限の間の休み時間）"), ("12:50", "12:50（昼休み）"), ("15:00", "15:00（3・4 限の間の休み時間）"),
        ("17:40", "17:40（5 限の途中）"), ("19:30", "19:30（夕方。授業はない）"), ("22:00", "22:00（夜）")]
PERIODS = [("1", "09:00", "10:40"), ("2", "10:50", "12:30"), ("3", "13:20", "15:00"), ("4", "15:10", "16:50"), ("5", "17:00", "18:40")]


def row_name(n):
    f, p = NODE_INFO[n][:2]
    return f"{f}F {CL_NAME[f] + ' の中' if p == 'CL' else PLACE_JA[p]}（{n}）"


def series():
    Y, d, m, _ = window_ratios("cover")
    U, _ = decompose(Y, 1.0)
    _, scores, d2, m2 = path_scores()
    assert (d == d2).all() and (m == m2).all()
    L = scores[LINE][2]
    return U, L, d, m


def means(U, L, d, m):
    slot = m // 10
    out = {}
    for name, days in GROUPS:
        k = np.isin(d, days)
        out[name] = (U[k].groupby(slot[k]).mean().reindex(range(144)), L[k].groupby(slot[k]).mean().reindex(range(144)))
    return out


def main():
    U, L, d, m = series()
    idx = U.index
    rows = []
    for n in ORDER:
        rows.append(pd.DataFrame({"time": idx, "place": row_name(n), "node": n, "value": 2 ** U[n].values, "unit": "x weekend"}))
    rows.append(pd.DataFrame({"time": idx, "place": "2F 5274 (line 6-8)", "node": np.nan, "value": L.values, "unit": "reception lost"}))
    pd.concat(rows).round(4).to_csv(os.path.join(HERE, "t18_day_where.csv"), index=False)

    M = means(U, L, d, m)
    tab = {}
    for name, (Um, Lm) in M.items():
        for n in ORDER:
            tab[(name, row_name(n))] = 2 ** Um[n]
        tab[(name, "2F 5274（6-8 の線）")] = Lm
    T = pd.DataFrame(tab)
    T.index = [f"{s // 6:02d}:{s % 6 * 10:02d}" for s in T.index]
    T.round(3).to_csv(os.path.join(HERE, "t18_day_where_mean.csv"))

    wk, we = M[GROUPS[0][0]], M[GROUPS[2][0]]
    thr_U, thr_L = we[0].max(), we[1].max()
    pd.set_option("display.width", 250)
    print("weekday mean, x weekend (5274: reception lost), at the snapshot times; * = above the weekend maximum of that place")
    snap = {}
    for t, _ in SNAP:
        s = hm(t) // 10
        col = {row_name(n): f"{2 ** wk[0][n][s]:.2f}" + ("*" if wk[0][n][s] > thr_U[n] else "") for n in ORDER}
        col["2F 5274（6-8 の線）"] = f"{wk[1][s]:.2f}" + ("*" if wk[1][s] > thr_L else "")
        snap[t] = col
    print(pd.DataFrame(snap).to_string()); print()
    print("weekend maximum per place (x weekend):", {n: round(2 ** thr_U[n], 2) for n in ORDER}, "5274 line:", round(thr_L, 3))
    print()
    # share of the 10-min windows above the weekend maximum, per part of the day (weekday mean)
    BLOCKS = [("0-6 h", "00:00", "06:00"), ("6-8:50", "06:00", "08:50"), ("8:50-18:40", "08:50", "18:40"),
              ("18:40-21 h", "18:40", "21:00"), ("21-24 h", "21:00", "24:00")]
    print("weekday mean above the weekend maximum, share of the 10-min windows per part of the day:")
    rows = {}
    for n in ORDER:
        rows[row_name(n)] = {b: float((wk[0][n].iloc[hm(a_) // 10:(1440 if c_ == "24:00" else hm(c_)) // 10] > thr_U[n]).mean())
                             for b, a_, c_ in BLOCKS}
    rows["2F 5274（6-8 の線）"] = {b: float((wk[1].iloc[hm(a_) // 10:(1440 if c_ == "24:00" else hm(c_)) // 10] > thr_L).mean())
                                 for b, a_, c_ in BLOCKS}
    print(pd.DataFrame(rows).T.round(2).to_string()); print()
    # evening and night: who is still there
    for a, b in (("19:00", "21:00"), ("21:00", "24:00"), ("00:00", "06:00")):
        s0, s1 = hm(a) // 10, (hm(b) if b != "24:00" else 1440) // 10
        print(f"weekday mean {a}-{b}:", {n: round(float(2 ** wk[0][n].iloc[s0:s1].mean()), 2) for n in ORDER})
    plot_heat(M, "fig_day_where", [g[0] for g in GROUPS])
    Md = {}
    slot = m // 10
    for day in WEEKEND + HOLIDAY + WEEKDAY:
        k = d == day
        Md[pd.Timestamp(day).strftime("%m/%d") + "（" + "月火水木金土日"[pd.Timestamp(day).dayofweek] + "）"] = (
            U[k].groupby(slot[k]).mean().reindex(range(144)), L[k].groupby(slot[k]).mean().reindex(range(144)))
    plot_heat(Md, "fig_day_where_days", list(Md), row_h=0.115, fs=6.6)
    plot_snapshots(wk, thr_U, thr_L)


def plot_heat(M, name, panels, row_h=0.18, fs=8):
    labels = []
    for n in ORDER:
        labels.append(row_name(n))
        if n == 9:
            labels.append("2F 5274 のあたり（6–8 の線）")
    nr = len(labels)
    ph = nr * row_h
    gap = 0.62
    H_ = len(panels) * (ph + gap) + 1.15
    W_ = 13.2
    fig = plt.figure(figsize=(W_, H_))
    left, right = 2.35 / W_, 1 - 0.25 / W_
    x = np.arange(145) / 6
    for i, pname in enumerate(panels):
        Um, Lm = M[pname]
        top = 1 - (0.55 + i * (ph + gap) + 0.32) / H_
        ax = fig.add_axes([left, top - ph / H_, right - left, ph / H_])
        img_b = np.full((nr, 144), np.nan); img_o = np.full((nr, 144), np.nan)
        r = 0
        for n in ORDER:
            img_b[r] = Um[n].values; r += 1
            if n == 9:
                img_o[r] = Lm.values; r += 1
        ax.pcolormesh(x, np.arange(nr + 1), np.ma.masked_invalid(img_b), cmap=SEQ, norm=NORM_B, shading="flat")
        ax.pcolormesh(x, np.arange(nr + 1), np.ma.masked_invalid(img_o), cmap=ORANGE, norm=NORM_O, shading="flat")
        ax.set_ylim(nr, 0); ax.set_xlim(0, 24)
        ax.set_yticks(np.arange(nr) + 0.5); ax.set_yticklabels(labels, fontsize=fs)
        for b in (6, 12):
            ax.axhline(b, color=INK, lw=1.0)
        for k, a, b in PERIODS:
            for t in (a, b):
                ax.axvline(hm(t) / 60, color=INK2, lw=0.5, ls=(0, (2, 2)))
            ax.text((hm(a) + hm(b)) / 120, -0.25, f"{k}限", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.text((hm("12:30") + hm("13:20")) / 120, -0.25, "昼", ha="center", va="bottom", fontsize=7.5, color=INK2)
        ax.set_xticks(range(0, 25, 2)); ax.set_xticklabels([f"{h}時" for h in range(0, 25, 2)], fontsize=8)
        for s_ in ("top", "right", "left", "bottom"):
            ax.spines[s_].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(pname, loc="left", fontsize=10.5, pad=13)
    # colour bars
    cb_y = 0.28 / H_
    cax = fig.add_axes([left, cb_y, 0.3, 0.12 / H_])
    cb = fig.colorbar(ScalarMappable(norm=NORM_B, cmap=SEQ), cax=cax, orientation="horizontal")
    tk = [1, 1.25, 1.5, 2, 2.5]
    cb.set_ticks(np.log2(tk)); cb.set_ticklabels([f"{v:g} 倍" for v in tk]); cb.ax.tick_params(labelsize=7.5)
    cb.outline.set_visible(False)
    fig.text(left, cb_y + 0.2 / H_, "その場所の電波の揺れ（土日の昼の何倍か。白＝土日と同じ＝人がいないときと同じ）", fontsize=8.5, va="bottom")
    cax2 = fig.add_axes([left + 0.47, cb_y, 0.2, 0.12 / H_])
    cb2 = fig.colorbar(ScalarMappable(norm=NORM_O, cmap=ORANGE), cax=cax2, orientation="horizontal")
    cb2.set_ticks([0, 0.2, 0.4, 0.6, 0.8]); cb2.set_ticklabels(["0", "20 %", "40 %", "60 %", "80 %"]); cb2.ax.tick_params(labelsize=7.5)
    cb2.outline.set_visible(False)
    fig.text(left + 0.47, cb_y + 0.2 / H_, "5274 の線：8→6 の電波が届かなくなった割合", fontsize=8.5, va="bottom")
    fig.text(0.01, 1 - 0.12 / H_, "1 日を通して、どこに人がいるか（10 分ごと）", fontsize=13, va="top")
    save(fig, name)


def plan_key(ax):
    """One floor with the names of the coloured places (for reading the snapshots)."""
    slab(ax, 2)
    for zk in sorted(ZONES, key=lambda z: -ZONES[z][3]):
        if zk in CLASSROOMS:
            room(ax, zk, 2, fill="#d6e6fb" if zk in ("X51",) else ("#fde0cf" if zk == "X74" else ROOM_FLOOR), label=False, wall=6)
        elif zk in ZONE_OF.values():
            room(ax, zk, 2, fill="#d6e6fb", wall=0, label=False, zorder=2)
    top, bot = P(0, BD1, 0)[1] + 18, P(0, BD0, 0)[1] - 18
    for zk, txt, where, dx in [("W_HALL", "西の階段・EV 前", "top", -70), ("X74", "5274（2 階だけ）", "top", 45), ("NE", "北東の廊下", "top", 10),
                               ("X51", "教室 5251・5351・5451", "bot", -45), ("C_CORR", "中央の廊下", "bot", -15),
                               ("EV_E", "東の階段・EV 前", "bot", 60), ("LABS_E", "東端の研究室", "bot", 120)]:
        x0, x1, d0, d1 = zone_xd(zk)
        u, v = P(0.5 * (x0 + x1), 0.5 * (d0 + d1), 0)
        ax.annotate(txt, xy=(u, v), xytext=(u + dx, top if where == "top" else bot), ha="center", va="bottom" if where == "top" else "top",
                    fontsize=8.6, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    u0, v0 = P(BX0, BD0, -10); u1, v1 = P(BX1, BD1, 10)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(u0 - 95, u1 + 60); ax.set_ylim(v0 - 45, v1 + 45)
    ax.set_title("色をぬった場所（各階とも同じ）", fontsize=9.5, loc="left", pad=0)


def plot_snapshots(wk, thr_U, thr_L):
    Um, Lm = wk
    fig = plt.figure(figsize=(15.5, 13.6))
    for i, (t, title) in enumerate(SNAP):
        s = hm(t) // 10
        r, c = divmod(i, 3)
        ax = fig.add_axes([0.005 + c * 0.332, 0.715 - r * 0.272, 0.325, 0.235])
        fills = {}
        for n in ORDER:
            f, p = NODE_INFO[n][:2]
            fills[(f, ZONE_OF[p])] = SEQ(NORM_B(max(Um[n][s], 0)))
        fills[(2, "X74")] = ORANGE(NORM_O(max(Lm[s], 0)))
        building(ax, fills, label_rooms=False, floor_labels="left")
        for n in ORDER:
            u, v = P(*node_xyz(n, lift=0))
            ax.scatter([u], [v], s=7, color=INK2, zorder=12)
        marks = [(ZONE_OF[NODE_INFO[n][1]], NODE_INFO[n][0]) for n in ORDER if Um[n][s] > thr_U[n]]
        if Lm[s] > thr_L:
            marks.append(("X74", 2))
        for zk, f in marks:
            x0, x1, d0, d1 = zone_xd(zk)
            person(ax, 0.5 * (x0 + x1), d0 + 0.35 * (d1 - d0), FLOOR_Z[f], s=1.15)
        limits(ax, left=55, right=8, bottom=8, top=8)
        ax.set_title(title, fontsize=11.5, loc="left", pad=2)
    plan_key(fig.add_axes([0.0, 0.0, 0.31, 0.15]))
    tk = [1, 1.25, 1.5, 2, 2.5]
    cax = fig.add_axes([0.36, 0.10, 0.2, 0.011])
    cb = fig.colorbar(ScalarMappable(norm=NORM_B, cmap=SEQ), cax=cax, orientation="horizontal")
    cb.set_ticks(np.log2(tk)); cb.set_ticklabels([f"{v:g} 倍" for v in tk]); cb.ax.tick_params(labelsize=8); cb.outline.set_visible(False)
    fig.text(0.36, 0.116, "青：その場所の電波の揺れ（土日の昼の何倍か。白＝土日と同じ）", fontsize=9.5)
    cax2 = fig.add_axes([0.36, 0.045, 0.13, 0.011])
    cb2 = fig.colorbar(ScalarMappable(norm=NORM_O, cmap=ORANGE), cax=cax2, orientation="horizontal")
    cb2.set_ticks([0, 0.4, 0.8]); cb2.set_ticklabels(["0", "40 %", "80 %"]); cb2.ax.tick_params(labelsize=8); cb2.outline.set_visible(False)
    fig.text(0.36, 0.061, "橙：5274（2 階）の線で電波が届かなくなった割合", fontsize=9.5)
    axp = fig.add_axes([0.625, 0.085, 0.03, 0.045]); axp.set_aspect("equal"); axp.axis("off")
    axp.set_xlim(-10, 10); axp.set_ylim(-2, 22)
    axp.add_patch(mpatches.Circle((0, 16.5), 3.6, color=PERSON))
    axp.add_patch(mpatches.FancyBboxPatch((-3.8, 0), 7.6, 12, boxstyle="round,pad=0,rounding_size=2.4", color=PERSON))
    fig.text(0.655, 0.105, "人の絵：土日にはどの時刻にも出なかった大きさの揺れ\n（＝人がいると判定。人数ではない）", fontsize=9.5, va="center")
    fig.text(0.625, 0.015, "平日 4 日（11/24〜27）の同じ時刻の平均。小さな点はノード。\n灰色の部屋は、中にノードもなく使える線も通らないので分からない。",
             fontsize=8.8, color=INK2)
    fig.text(0.005, 0.995, "平日の 1 日：時刻ごとに、どこに人がいるか（立体図）", fontsize=15, va="top")
    save(fig, "fig_3d_day")


if __name__ == "__main__":
    main()
