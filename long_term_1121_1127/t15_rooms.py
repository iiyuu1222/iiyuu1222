# -*- coding: utf-8 -*-
"""
Task 15: which classroom has a class in which period - from the RSSI alone (node positions from the installation map, t14).

Only three classrooms have a node inside: 5251 (node 9, 2F), 5351 (node 13, 3F), 5451 (node 16, 4F). Other classrooms
(5241, 5242, 5274, 5341, 5342, 5374, 5441, ...) have no node inside and cannot be judged one by one.

1) Fluctuation per link and 10-min window: y = log2(SD / the link's median SD on weekend daytime), SD floored at 0.3 dB.
   Links: all 212 directed links that have an SD in >= 50 % of the weekend-daytime and of the weekday-daytime windows.
2) Per window, y of every link is split into a term per node (people near that node) and a rest per link:
       y_link = u_a + u_b + r_link       (a, b = the two nodes of the link; ridge least squares, lambda = 1)
   so that a classroom node's term is not just the busy corridor at the other end of its links.
3) Per classroom, day (11/23-27) and period: mean of the node term over the period core (8 windows of 10 min).
   "No class" reference: the same mean over every 80-min block of the weekday evenings 19:00-20:30 (11/23-27; people are
   still in the building but there is no class). Threshold = the highest of these blocks for that room.
   Label: <= threshold -> no class; up to 10 % above it (as a ratio) -> unsure; more than 10 % above -> class.
   (A first try with a two-group mixture against the weekend failed: the weekend is quieter than a weekday without class,
   and for 5351 the class share went to 100 %.)
4) Independent check (windows not used in 3): the 10-min break windows (8:50, 10:40, 12:30, 13:10, 15:00, 16:50, 18:40).
   If a class ends or starts at a break, people leave or enter the room, so the room's term should rise; if the room has
   no class before and after the break, it should not.
5) Robustness: the labels again with lambda 0.3 and 3, with the 123 links of t1-t8 only, and with the node median of the
   link ratios (the t13/t14 measure, no split into nodes).
6) Level (mean RSSI) as a second feature was checked and dropped: its change from the weekend stays large on weekday nights
   (e.g. node 9: 0.2-1.3 on log2 scale), i.e. it follows changes in the room (doors, chairs), not people being there.

Outputs: t15_rooms.csv, t15_rooms_variants.csv, t15_breaks.csv, fig_rooms.(pdf|png), fig_rooms_check.(pdf|png)
"""
import warnings
from mlfeat import *
from t14_locations import NODE_INFO
from matplotlib.colors import Normalize

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOMS = {"5251": 9, "5351": 13, "5451": 16}
CLASS_DAYS = HOLIDAY + WEEKDAY
BREAKS = [("08:50", None, 1), ("10:40", 1, 2), ("12:30", 2, None), ("13:10", None, 3), ("15:00", 3, 4), ("16:50", 4, 5),
          ("18:40", 5, None)]
DOW = {"2026-11-23": "Mon 11/23", "2026-11-24": "Tue 11/24", "2026-11-25": "Wed 11/25", "2026-11-26": "Thu 11/26",
       "2026-11-27": "Fri 11/27"}


def window_ratios(link_set="cover"):
    t, Xall = load_rssi()
    mu, va, sd, cnt, _ = window_stats(t, Xall, "10min", 5)
    idx = sd.index
    d = np.asarray(idx.strftime("%Y-%m-%d")); m = np.asarray(idx.hour * 60 + idx.minute)
    ref = category(idx) == "weekend_day"
    if link_set == "cover":
        wkd = np.isin(d, CLASS_DAYS) & (m >= 540) & (m < 1080)
        ok = (sd[ref].notna().mean() >= 0.5) & (sd[wkd].notna().mean() >= 0.5)
        links = list(sd.columns[ok.values])
    else:
        links = list(select_links(Xall)[0].columns)
    S = sd[links].clip(lower=0.3)
    return np.log2(S / S[ref].median()), d, m, ref


def decompose(Y, lam=1.0):
    nodes = sorted(NODE_INFO); ni = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((Y.shape[1], len(nodes)))
    for k, L in enumerate(Y.columns):
        a, b = node_pair(L); A[k, ni[a]] = 1; A[k, ni[b]] = 1
    Yv = Y.values; U = np.full((len(Y), len(nodes)), np.nan); R = np.full(Yv.shape, np.nan)
    for w in range(len(Y)):
        o = np.isfinite(Yv[w])
        if o.sum() < 30:
            continue
        Aw = A[o]
        U[w] = np.linalg.solve(Aw.T @ Aw + lam * np.eye(len(nodes)), Aw.T @ Yv[w, o])
        R[w, o] = Yv[w, o] - Aw @ U[w]
    return pd.DataFrame(U, index=Y.index, columns=nodes), pd.DataFrame(R, index=Y.index, columns=Y.columns)


def node_median(Y):
    return pd.DataFrame({n: Y[[L for L in Y.columns if n in node_pair(L)]].median(axis=1) for n in sorted(NODE_INFO)})


def period_means(U, d, m, days):
    rows = []
    for day in days:
        for k, (a, b) in enumerate(TT_CORE, 1):
            msk = (d == day) & (m >= hm(a)) & (m + 10 <= hm(b))
            for room, n in ROOMS.items():
                rows.append({"room": room, "node": n, "day": day, "period": k, "score": U[n][msk].mean()})
    return pd.DataFrame(rows)


def ref_blocks(U, d, m, n, days, t0, t1):
    out = []
    for day in days:
        s = U[n][(d == day) & (m >= t0) & (m < t1)]
        out += list(s.rolling(8).mean().dropna().values)
    return np.array(out)


MARGIN = np.log2(1.10)   # "unsure" band: up to 10 % above the threshold


def label_rooms(U, d, m):
    P = period_means(U, d, m, CLASS_DAYS)
    info = {}
    for room, n in ROOMS.items():
        ev = ref_blocks(U, d, m, n, CLASS_DAYS, 19 * 60, 20 * 60 + 30)
        we = ref_blocks(U, d, m, n, WEEKEND, 9 * 60, 18 * 60 + 40)
        thr = ev.max()
        sel = P.room == room
        P.loc[sel, "threshold"] = thr
        info[room] = {"evening_blocks": len(ev), "evening_mean_x": 2 ** ev.mean(), "threshold_x": 2 ** thr,
                      "weekend_blocks": len(we), "weekend_max_x": 2 ** we.max()}
    P["label"] = np.where(P.score <= P.threshold, "none", np.where(P.score <= P.threshold + MARGIN, "unsure", "class"))
    return P, info


def breaks_check(U, d, m, P):
    rows = []
    lab = P.set_index(["room", "day", "period"]).label
    for day in CLASS_DAYS:
        for t0, kp, kn in BREAKS:
            msk = (d == day) & (m == hm(t0))
            for room, n in ROOMS.items():
                before = lab[(room, day, kp)] if kp else "none"
                after = lab[(room, day, kn)] if kn else "none"
                if before == "class" or after == "class":
                    kind = "class ends or starts"
                elif "unsure" in (before, after):
                    kind = "unsure"
                else:
                    kind = "no class before or after"
                rows.append({"room": room, "day": day, "break": t0, "before": before, "after": after, "kind": kind,
                             "score": U[n][msk].mean()})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    Y, d, m, ref = window_ratios("cover")
    print(f"links used: {Y.shape[1]} of 212")
    U, R = decompose(Y, 1.0)
    P, info = label_rooms(U, d, m)
    P["ratio"] = 2 ** P.score
    for room, v in info.items():
        print(room, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
    print()
    T = P.pivot_table(index=["room"], columns=["day", "period"], values="ratio")
    T.columns = [f"{c[0][5:]} P{c[1]}" for c in T.columns]
    print("fluctuation of the classroom node, x weekend (period cores):")
    print(T.round(2).to_string()); print()
    L = P.pivot_table(index="room", columns=["day", "period"], values="label", aggfunc="first")
    L.columns = [f"{c[0][5:]} P{c[1]}" for c in L.columns]
    print(L.replace({"class": "C", "none": "-", "unsure": "?"}).to_string()); print()
    print("labels per room:"); print(P.groupby("room").label.value_counts().unstack(fill_value=0).to_string()); print()
    # night control: the classroom node term at night, per day
    night = (m < 360)
    print("night (0-6 h) mean of the node term, per day:")
    print(pd.DataFrame({r: U[n][night].groupby(d[night]).mean() for r, n in ROOMS.items()}).round(3).to_string()); print()

    B = breaks_check(U, d, m, P)
    print("break windows (independent check):")
    print(B.groupby(["room", "kind"]).score.agg(["count", "mean", "median", "min", "max"]).round(2).to_string()); print()
    from scipy.stats import mannwhitneyu
    for room in ROOMS:
        b = B[B.room == room]
        x = b[b.kind == "class ends or starts"].score; y = b[b.kind == "no class before or after"].score
        if len(x) and len(y):
            print(f"{room}: break x weekend, class ends/starts median {2 ** x.median():.2f} (n={len(x)}) vs no class before/after "
                  f"median {2 ** y.median():.2f} (n={len(y)}); one-sided Mann-Whitney p = {mannwhitneyu(x, y, alternative='greater').pvalue:.4f}")
    print()

    # robustness of the labels
    var = {"lambda 1 (main)": P.set_index(["room", "day", "period"]).label}
    for name, Uv in (("lambda 0.3", decompose(Y, 0.3)[0]), ("lambda 3", decompose(Y, 3.0)[0]),
                     ("123 links", decompose(window_ratios("123")[0], 1.0)[0]), ("node median, no split", node_median(Y))):
        var[name] = label_rooms(Uv, d, m)[0].set_index(["room", "day", "period"]).label
    V = pd.DataFrame(var)
    main_lab = V["lambda 1 (main)"]
    agree = {c: float((V[c] == main_lab).mean()) for c in V.columns}
    print("agreement with the main labels:", {k: round(v, 3) for k, v in agree.items()})
    for room in ROOMS:
        sub = V.loc[room]
        print(room, {c: int((sub[c] == sub["lambda 1 (main)"]).sum()) for c in V.columns}, "of", len(sub))
    print()
    V.reset_index().to_csv(os.path.join(HERE, "t15_rooms_variants.csv"), index=False)

    # links of the classroom nodes: where the movement goes (same-floor links of each classroom node, class vs break)
    wk = np.isin(d, WEEKDAY)

    def pm(spans):
        msk = np.zeros(len(m), bool)
        for a, b in spans:
            msk |= (m >= hm(a)) & (m + 10 <= hm(b))
        return msk
    rows = []
    for room, n in ROOMS.items():
        for Lk in Y.columns:
            a, b = node_pair(Lk)
            if n in (a, b):
                o = b if a == n else a
                rows.append({"room": room, "link": Lk, "other_node": o, "other_floor": NODE_INFO[o][0], "other_place": NODE_INFO[o][1],
                             "class_x_weekend": 2 ** Y[Lk][wk & pm(TT_CORE)].median(), "break_x_weekend": 2 ** Y[Lk][wk & pm(TT_BREAKS)].median()})
    K = pd.DataFrame(rows).sort_values(["room", "break_x_weekend"], ascending=[True, False])
    print("links of the classroom nodes (weekdays, median x weekend):")
    print(K.round(2).to_string(index=False)); print()

    P.round(4).to_csv(os.path.join(HERE, "t15_rooms.csv"), index=False)
    B.round(4).to_csv(os.path.join(HERE, "t15_breaks.csv"), index=False)
    plot_rooms(P)
    plot_check(U, d, m, B)


def plot_rooms(P):
    rooms = list(ROOMS)
    fig, ax = plt.subplots(figsize=(10.5, 2.5))
    norm = Normalize(1.0, 3.0)
    for i, room in enumerate(rooms):
        for j, day in enumerate(CLASS_DAYS):
            for k in range(1, 6):
                r = P[(P.room == room) & (P.day == day) & (P.period == k)].iloc[0]
                x = j * 6 + (k - 1)
                ax.add_patch(plt.Rectangle((x, i), 0.94, 0.9, facecolor=SEQ(norm(r.ratio)), edgecolor="none"))
                if r.label == "none":
                    ax.add_patch(plt.Rectangle((x, i), 0.94, 0.9, facecolor="none", edgecolor=AXIS, hatch="////", lw=0))
                elif r.label == "unsure":
                    ax.add_patch(plt.Rectangle((x + 0.04, i + 0.04), 0.86, 0.82, facecolor="none", edgecolor=C2, lw=1.4, ls="--"))
                ax.text(x + 0.47, i + 0.45, f"{r.ratio:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if r.ratio > 2.2 else INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.8) if r.label == "none" else None)
    for j, day in enumerate(CLASS_DAYS):
        ax.text(j * 6 + 2.47, -0.25, DOW[day], ha="center", va="bottom", fontsize=8.5)
        for k in range(1, 6):
            ax.text(j * 6 + k - 0.53, 3.0, f"P{k}", ha="center", va="top", fontsize=7, color=INK2)
    for i, room in enumerate(rooms):
        ax.text(-0.3, i + 0.45, f"{room} ({NODE_INFO[ROOMS[room]][0]}F, node {ROOMS[room]})", ha="right", va="center", fontsize=8.5)
    ax.set_xlim(-0.1, 29.1); ax.set_ylim(3.3, -0.6); ax.axis("off")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("fluctuation x weekend", fontsize=8); cb.outline.set_visible(False)
    fig.text(0.42, -0.08, "Number = fluctuation of the classroom node in the period core (x weekend). Threshold = highest 80-min value of "
             "the same node on weekday evenings 19:00-20:30 (no class):\n5251 {:.2f}, 5351 {:.2f}, 5451 {:.2f}. "
             "Hatched = at or below the threshold (no class); dashed orange = up to 10 % above (unsure); plain = class."
             .format(*[2 ** P[P.room == r].threshold.iloc[0] for r in ROOMS]), ha="center", fontsize=7.5, color=INK2)
    save(fig, "fig_rooms")


def plot_check(U, d, m, B):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.2), gridspec_kw={"width_ratios": [2.3, 1]})
    day = "2026-11-24"
    sel = (d == day) & (m >= 8 * 60) & (m < 20 * 60)
    x = m[sel] / 60 + 5 / 60
    for (a, b) in TT_PERIODS:
        a1.axvspan(hm(a) / 60, hm(b) / 60, color=GRID, lw=0, zorder=0)
    for k, (a, b) in enumerate(TT_PERIODS, 1):
        a1.text((hm(a) + hm(b)) / 120, 3.55, f"P{k}", ha="center", va="top", fontsize=8, color=INK2)
    for (room, n), c in zip(ROOMS.items(), (C1, C2, C3)):
        a1.plot(x, 2 ** U[n][sel], color=c, lw=1.6, label=f"{room} (node {n})")
    a1.axhline(1, color=AXIS, lw=0.8, ls=":")
    a1.set_ylim(0.6, 3.6); a1.set_xlim(8, 20)
    a1.set_xticks(range(8, 21, 2)); a1.set_xticklabels([f"{h}:00" for h in range(8, 21, 2)])
    a1.set_ylabel("fluctuation x weekend"); a1.legend(loc="upper right", fontsize=7.5, ncol=3, bbox_to_anchor=(1.0, 0.93))
    a1.set_title(f"Tue 11/24, 10-min windows (grey = periods). 5251: P5 like the weekend", fontsize=9, loc="left")
    kinds = ["no class before or after", "class ends or starts"]
    w = 0.36
    for i, (kind, c) in enumerate(zip(kinds, (AXIS, C1))):
        vals = [2 ** B[(B.room == r) & (B.kind == kind)].score.median() for r in ROOMS]
        cnts = [int(((B.room == r) & (B.kind == kind)).sum()) for r in ROOMS]
        xs = np.arange(len(ROOMS)) + (i - 0.5) * w
        a2.bar(xs, vals, w * 0.92, color=c, label=kind)
        for xx, v, nn in zip(xs, vals, cnts):
            if nn:
                a2.text(xx, v + 0.04, f"n={nn}", ha="center", va="bottom", fontsize=7, color=INK2)
    a2.axhline(1, color=AXIS, lw=0.8, ls=":")
    a2.set_xticks(range(len(ROOMS))); a2.set_xticklabels(list(ROOMS))
    a2.set_ylabel("break window, x weekend (median)")
    a2.set_title("Breaks (not used for the labels)", fontsize=9, loc="left")
    a2.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    a2.set_ylim(0, max(3.0, a2.get_ylim()[1]))
    fig.tight_layout()
    save(fig, "fig_rooms_check")


if __name__ == "__main__":
    main()
