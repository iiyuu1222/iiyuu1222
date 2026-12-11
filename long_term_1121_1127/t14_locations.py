# -*- coding: utf-8 -*-
"""
Task 14: the real node positions (map given by the user, 2026-12-11) - checking the RSSI-only estimates, and WHERE people are.

Node positions: read off the installation map (plan figures 3-5 with node numbers). Each of the six places has one node on
2F, 3F and 4F. Coordinates are map pixels of that figure, per floor, with the central-corridor node at (0, 0); y points down
on the map and is flipped for plotting. Only relative positions matter (no metres are known).

1) Check of the RSSI-only estimates made before the map was known:
   - the six vertical stacks (common.STACKS, from RSSI only) against the six places,
   - the floor order inside each stack,
   - the matching of the night-RSSI layout (MDS, t13_node_layout.csv) to the six places: rank of the true assignment among
     all 720 assignments by Procrustes residual (similarity transform with reflection).
2) Radio propagation: night median RSSI (0-6 h, both directions averaged) of same-floor pairs against map distance, and of
   vertical pairs (same place) against the number of floors between them.
3) Where people are: activity ratio = 10-min SD / the same link's median 10-min SD on weekend daytime (floor 0.3 dB), as in
   t13. Weekdays 11/24-27. Phases (10-min clock windows): before 1st period 8:20-8:50, class (period cores), breaks (10:40,
   12:30, 13:10, 15:00, 16:50), lunch middle (12:40-13:10), evening 18:50-20:30. Node value = median over its links (123 links);
   per same-floor link (all 212 links, if it has an SD in >= 50 % of the windows of both the phase and the weekend reference).

Outputs: t14_nodes.csv, t14_check.csv, t14_where_nodes.csv, t14_where_links.csv, t14_propagation.csv,
         fig_where_map.(pdf|png), fig_layout_check.(pdf|png)
"""
import itertools
import warnings
from mlfeat import *
from matplotlib.colors import Normalize

warnings.filterwarnings("ignore", category=RuntimeWarning)

PLACES = {  # key: (English label for figures, Japanese label for the report)
    "W": ("west stairs / EV", "西の階段・EV 前（廊下）"),
    "CL": ("classroom x251/x351/x451", "教室 5251・5351・5451 の中"),
    "C": ("central corridor (WC / EV)", "中央の廊下（WC・EV 前）"),
    "NE": ("north-east corridor", "北東の廊下（研究室側）"),
    "EV": ("east stairs / EV", "東の階段・EV 前"),
    "E": ("east end (labs)", "東端（研究室側）"),
}
NODE_INFO = {  # node: (floor, place, map x, map y) - map pixels, central-corridor node of each floor at (0, 0)
    6: (2, "W", -187, -76), 9: (2, "CL", -154, 35), 8: (2, "C", 0, 0), 4: (2, "NE", 125, -93), 3: (2, "E", 260, -31), 7: (2, "EV", 124, 40),
    18: (3, "W", -193, -75), 13: (3, "CL", -157, 37), 11: (3, "C", 0, 0), 10: (3, "NE", 125, -94), 12: (3, "E", 247, 4), 22: (3, "EV", 122, 27),
    17: (4, "W", -197, -79), 16: (4, "CL", -158, 37), 15: (4, "C", 0, 0), 14: (4, "NE", 130, -97), 23: (4, "E", 252, 0), 24: (4, "EV", 128, 27),
}
PHASES = [("before P1", [("08:20", "08:50")]), ("class", TT_CORE), ("break", TT_BREAKS),
          ("lunch", [("12:40", "13:10")]), ("evening", [("18:50", "20:30")])]


def nodes_table():
    N = pd.DataFrame([{"node": n, "floor": f, "place": p, "place_en": PLACES[p][0], "place_ja": PLACES[p][1], "x": x, "y": y,
                       "stack_from_rssi": stack_of(n)} for n, (f, p, x, y) in NODE_INFO.items()]).sort_values(["floor", "x"])
    N.to_csv(os.path.join(HERE, "t14_nodes.csv"), index=False)
    return N.set_index("node")


def check(N):
    rows = []
    for s, nodes in STACKS.items():
        places = N.loc[list(nodes), "place"].tolist()
        floors = N.loc[list(nodes), "floor"].tolist()
        rows.append({"stack": s, "nodes_in_assumed_floor_order_2F_3F_4F": "-".join(map(str, nodes)), "real_place": "/".join(sorted(set(places))),
                     "same_place": len(set(places)) == 1, "real_floors": "-".join(map(str, floors)),
                     "floor_order_correct": floors == [2, 3, 4]})
    C = pd.DataFrame(rows)
    # layout matching (as done before the map was known)
    L = pd.read_csv(os.path.join(HERE, "t13_node_layout.csv"))
    A = L.groupby("stack")[["x", "y"]].mean()
    stacks = list(A.index)
    true_place = {s: N.loc[STACKS[s][0], "place"] for s in stacks}
    P = N.groupby("place")[["x", "y"]].mean()
    places = list(P.index)
    B = P.values * np.array([1, -1])

    def resid(X, Y):
        Xc, Yc = X - X.mean(0), Y - Y.mean(0)
        U, sv, Vt = np.linalg.svd(Xc.T @ Yc)
        R = U @ Vt; sc = sv.sum() / (Xc ** 2).sum()
        return np.sqrt(((Yc - sc * Xc @ R) ** 2).sum() / (Yc ** 2).sum()), (Xc, Yc, sc, R)

    res = []
    for perm in itertools.permutations(range(6)):
        r, _ = resid(A.values, B[list(perm)])
        res.append((r, {stacks[i]: places[perm[i]] for i in range(6)}))
    res.sort(key=lambda z: z[0])
    rank = next(i for i, (_, a) in enumerate(res, 1) if a == true_place)
    # behaviour rule used before the map: the stack holding the node with period-dependent activity (node 9) is the classroom
    res_cl = [z for z in res if z[1]["S6"] == "CL"]
    rank_cl = next(i for i, (_, a) in enumerate(res_cl, 1) if a == true_place)
    summ = {"assignments": len(res), "true_assignment_rank": rank, "true_residual": [r for r, a in res if a == true_place][0],
            "best_residual": res[0][0], "median_residual": float(np.median([r for r, _ in res])),
            "rank_when_classroom_rule_applied": rank_cl, "assignments_left_by_rule": len(res_cl),
            "correct_places_in_best_geometric": sum(res[0][1][s] == true_place[s] for s in stacks)}
    _, (Xc, Yc, sc, R) = resid(A.values, B[[places.index(true_place[s]) for s in stacks]])
    fitted = pd.DataFrame(sc * Xc @ R + B[[places.index(true_place[s]) for s in stacks]].mean(0), index=stacks, columns=["x", "y"])
    C.to_csv(os.path.join(HERE, "t14_check.csv"), index=False)
    print(C.to_string(index=False)); print()
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}); print()
    return C, summ, fitted, P, true_place


def propagation(N):
    t, Xall = load_rssi()
    night = np.asarray(pd.DatetimeIndex(t).hour < 6)
    med = {}
    for L in Xall.columns:
        v = Xall[L].values[night]
        if np.isfinite(v).sum() >= 50:
            med[node_pair(L)] = np.nanmedian(v)
    rows = []
    for a, b in itertools.combinations(sorted(NODE_INFO), 2):
        vals = [med[p] for p in ((a, b), (b, a)) if p in med]
        fa, pa, xa, ya = NODE_INFO[a]; fb, pb, xb, yb = NODE_INFO[b]
        rows.append({"a": a, "b": b, "floors_apart": abs(fa - fb), "same_place": pa == pb, "map_distance": np.hypot(xa - xb, ya - yb),
                     "night_rssi": np.mean(vals) if vals else np.nan, "observed": bool(vals)})
    R = pd.DataFrame(rows)
    R.round(2).to_csv(os.path.join(HERE, "t14_propagation.csv"), index=False)
    s = R[(R.floors_apart == 0) & R.observed]
    k = np.polyfit(np.log10(s.map_distance), s.night_rssi, 1)
    print(f"same floor: {len(s)} pairs observed of {(R.floors_apart == 0).sum()}; RSSI = {k[1]:.1f} {k[0]:+.1f} log10(map distance), "
          f"corr {np.corrcoef(np.log10(s.map_distance), s.night_rssi)[0, 1]:.2f}")
    v = R[R.same_place]
    for f in (1, 2):
        q = v[v.floors_apart == f]
        print(f"vertical, {f} floor(s) apart: observed {q.observed.sum()}/{len(q)}, median night RSSI {q.night_rssi.median():.1f} dBm")
    o = R[~R.same_place & (R.floors_apart > 0)]
    for f in (1, 2):
        q = o[o.floors_apart == f]
        print(f"other places, {f} floor(s) apart: observed {q.observed.sum()}/{len(q)}, median night RSSI {q.night_rssi.median():.1f} dBm")
    print()
    return R


def where(N):
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    out = {}
    for name, M in (("123", X), ("212", Xall)):
        mu, va, sd, cnt, _ = window_stats(t, M, "10min", 5)
        out[name] = sd
    idx = out["123"].index
    d = np.asarray(idx.strftime("%Y-%m-%d")); m = np.asarray(idx.hour * 60 + idx.minute)
    cat = category(idx)
    ref = cat == "weekend_day"
    wk = np.isin(d, WEEKDAY)

    def phase_mask(spans):
        msk = np.zeros(len(m), bool)
        for a, b in spans:
            msk |= (m >= hm(a)) & (m + 10 <= hm(b))
        return wk & msk

    nrows, lrows = [], []
    for ph, spans in PHASES:
        pm = phase_mask(spans)
        sd = out["123"]
        r = sd[pm].median() / sd[ref].median().clip(lower=0.3)
        for n in NODE_INFO:
            nrows.append({"phase": ph, "node": n, "ratio": r[[L for L in sd.columns if n in node_pair(L)]].median(), "windows": int(pm.sum())})
        sd = out["212"]
        ok = (sd[pm].notna().mean() >= 0.5) & (sd[ref].notna().mean() >= 0.5)
        r = sd[pm].median() / sd[ref].median().clip(lower=0.3)
        for L in sd.columns[ok.values]:
            a, b = node_pair(L)
            if NODE_INFO[a][0] == NODE_INFO[b][0]:
                lrows.append({"phase": ph, "link": L, "a": a, "b": b, "floor": NODE_INFO[a][0], "ratio": r[L]})
    Wn = pd.DataFrame(nrows).merge(N[["floor", "place", "place_ja"]], left_on="node", right_index=True)
    Wl = pd.DataFrame(lrows)
    Wn.round(3).to_csv(os.path.join(HERE, "t14_where_nodes.csv"), index=False)
    Wl.round(3).to_csv(os.path.join(HERE, "t14_where_links.csv"), index=False)
    T = Wn.pivot_table(index=["floor", "place", "node"], columns="phase", values="ratio")[[p for p, _ in PHASES]]
    pd.set_option("display.width", 200)
    print(T.round(2).to_string()); print()
    print("by place (median of the 3 floors):"); print(Wn.pivot_table(index="place", columns="phase", values="ratio", aggfunc="median")[[p for p, _ in PHASES]].round(2).to_string()); print()
    print("by floor (median of the 6 places):"); print(Wn.pivot_table(index="floor", columns="phase", values="ratio", aggfunc="median")[[p for p, _ in PHASES]].round(2).to_string()); print()
    mv = Wn.pivot_table(index="node", columns="phase", values="ratio")
    mv = (mv["break"] / mv["class"]).sort_values(ascending=False)
    print("break / class per node:", mv.round(2).to_dict()); print()
    print("same-floor links per phase:", Wl.groupby("phase").size().to_dict())
    return Wn, Wl


def plot_where(N, Wn, Wl):
    phases = ["class", "break", "lunch", "evening"]
    fig, axes = plt.subplots(3, len(phases), figsize=(12, 6.6), sharex=True, sharey=True)
    norm = Normalize(1.0, 3.0)
    for i, f in enumerate((4, 3, 2)):
        for j, ph in enumerate(phases):
            ax = axes[i, j]
            for _, r in Wl[(Wl.phase == ph) & (Wl.floor == f)].iterrows():
                xa, ya = NODE_INFO[r.a][2:]; xb, yb = NODE_INFO[r.b][2:]
                ax.plot([xa, xb], [-ya, -yb], color=SEQ(norm(r.ratio)), lw=1.0 + 1.6 * norm(r.ratio), alpha=0.9, zorder=1,
                        solid_capstyle="round")
            w = Wn[(Wn.phase == ph) & (Wn.floor == f)]
            sc = ax.scatter([NODE_INFO[n][2] for n in w.node], [-NODE_INFO[n][3] for n in w.node], c=w.ratio, cmap=SEQ, norm=norm,
                            s=230, edgecolor=INK2, lw=0.6, zorder=2)
            for _, r in w.iterrows():
                ax.text(NODE_INFO[r.node][2], -NODE_INFO[r.node][3], str(int(r.node)), ha="center", va="center", fontsize=7,
                        color="white" if r.ratio > 2.0 else INK, zorder=3)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title({"class": "Class (period cores)", "break": "Breaks (10 min after each period)", "lunch": "Lunch (12:40-13:10)",
                              "evening": "Evening (18:50-20:30)"}[ph], fontsize=9)
            if j == 0:
                ax.text(-0.02, 0.5, f"{f}F", transform=ax.transAxes, ha="right", va="center", fontsize=11, color=INK)
    axes[0, 0].set_xlim(-235, 300); axes[0, 0].set_ylim(-80, 130)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("10-min SD / weekend daytime SD (1 = like the weekend)"); cb.outline.set_visible(False)
    fig.text(0.45, 0.0, "Weekdays 11/24-27. Circles: nodes at their installed places (median over each node's links). Lines: links between two "
             "nodes on the same floor.\nPlaces (2F/3F/4F): 6/18/17 west stairs-EV, 9/13/16 classrooms 5251/5351/5451, 8/11/15 central corridor (WC-EV), "
             "4/10/14 north-east corridor, 7/22/24 east stairs-EV, 3/12/23 east end (labs).", ha="center", fontsize=7.5, color=INK2)
    save(fig, "fig_where_map")


def plot_check(summ, fitted, P, true_place):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for s, (x, y) in fitted.iterrows():
        tx, ty = P.loc[true_place[s], "x"], -P.loc[true_place[s], "y"]
        ax.annotate("", xy=(tx, ty), xytext=(x, y), arrowprops=dict(arrowstyle="->", color=AXIS, lw=0.9))
        ax.scatter([x], [y], s=60, facecolor="white", edgecolor=C2, lw=1.4, zorder=3)
        ax.text(x + 12, y, s, ha="left", va="center", fontsize=8, color=C2)
    # place label on the side away from its matched stack, so the two never overlap
    stack_of = {pl: s for s, pl in true_place.items()}
    for p, (x, y) in P.iterrows():
        ax.scatter([x], [-y], s=60, color=C1, zorder=4)
        below = fitted.loc[stack_of[p], "y"] >= -y if p in stack_of else True
        ax.text(x, -y - 14 if below else -y + 14, PLACES[p][0], ha="center",
                va="top" if below else "bottom", fontsize=7, color=INK2)
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"Stacks placed from night RSSI only (orange) vs installed places (blue): true assignment ranks "
                 f"{summ['true_assignment_rank']} of {summ['assignments']} by fit", fontsize=8.5, loc="left")
    fig.tight_layout()
    save(fig, "fig_layout_check")


def main():
    N = nodes_table()
    C, summ, fitted, P, true_place = check(N)
    propagation(N)
    Wn, Wl = where(N)
    plot_where(N, Wn, Wl)
    plot_check(summ, fitted, P, true_place)


if __name__ == "__main__":
    main()
