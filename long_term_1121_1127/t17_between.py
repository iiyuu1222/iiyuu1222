# -*- coding: utf-8 -*-
"""
Task 17: people BETWEEN two nodes - which rooms along a link's line have people, beyond what the two end nodes show.

Rooms: rough outlines read off the installation map by eye (same layout on 2F, 3F and 4F; map pixels relative to the
central-corridor node, scaled to the units of t14.NODE_INFO). Each same-floor node pair: the rooms its straight line crosses
(share of the line's length). Approximate - the outlines are not surveyed.

Path score per directed link and 10-min window (both use only the RSSI sheet):
  fluct  the link's fluctuation (log2 x weekend, t15) minus what its two end nodes predict. The end-node terms come from
         the ridge split of t15 fitted WITHOUT this node pair (leave-pair-out), then y = a + b * prediction is fitted over the
         week; the rest is the score. Used only if the link follows its end nodes (correlation >= 0.4).
  recv   loss of reception on the link (weekday-evening median minus the window) minus the larger of the median losses of
         the sender's other links and of the receiver's other links. Used only if the link has reception >= 0.5 on
         weekday evenings and its weekend periods stay below 0.15. Days on which the link is not received at all between
         8 and 20 h (a radio outage, not people) are left out.
Pair score = mean over the usable directions. A pair is "people between" in a period core (or a break window) if
  fluct > weekend max + 0.15   or   recv > max(weekend max, 0.10) + 0.10
(weekend max = highest of the 10 weekend period cores, 11/21-22). Weekend periods are therefore never "between" by
construction; this is not a check.

Check: links whose line crosses a classroom should be "between" more often in class than links that cross only corridors,
stairs or labs; corridor links should be "between" more often in breaks than in class.

Outputs: t17_paths.csv, t17_between.csv, t17_between_summary.csv, t17_between_variants.csv, fig_between_map.(pdf|png), fig_between_periods.(pdf|png)
"""
import warnings
from t15_rooms import *
from t14_locations import PLACES
from matplotlib.colors import Normalize

warnings.filterwarnings("ignore")

S = 0.79  # map pixels of the user's map -> NODE_INFO units
# (key, x0, x1, y0, y1) in map pixels relative to the central node; checked in this order (rooms before corridors)
ZONES_PX = [("X51", -201, -78, -7, 53), ("X74", -223, -85, -86, -35), ("X41", -75, -1, -85, -45), ("X42", -75, -1, -122, -85),
            ("X61", -58, -1, 13, 90), ("WC_C", -73, -11, -45, -10), ("WC_E", 95, 157, -52, 3), ("EV_E", 132, 167, 18, 68),
            ("NE", 102, 167, -140, -52), ("LABS_E", 167, 332, -77, 68), ("W_HALL", -258, -200, -142, 55),
            ("W_CORR", -201, -62, -35, -7), ("C_CORR", -78, 132, -17, 18)]
ZONES = {k: (x0 * S, x1 * S, y0 * S, y1 * S) for k, x0, x1, y0, y1 in ZONES_PX}
ROOM_NAMES = {  # per floor; None = same name on all floors
    "X51": {2: "5251", 3: "5351", 4: "5451"}, "X74": {2: "5274", 3: "5374", 4: "4F room (no number)"},
    "X41": {2: "5241", 3: "5341", 4: "5441"}, "X42": {2: "5242", 3: "5342", 4: "grad room"},
    "X61": {2: "5261/5262", 3: "5361/5362", 4: "5461"}, "WC_C": "central WC/EV", "WC_E": "east WC/EV", "EV_E": "east stairs/EV",
    "NE": "north-east corridor/labs", "LABS_E": "east labs", "W_HALL": "west stairs/hall", "W_CORR": "west corridor",
    "C_CORR": "central corridor"}
CLASSROOMS = {"X51", "X74", "X41", "X42", "X61"}


def room_name(z, floor):
    v = ROOM_NAMES[z]
    return v[floor] if isinstance(v, dict) else v


def crossing(a, b):
    xa, ya = NODE_INFO[a][2:]; xb, yb = NODE_INFO[b][2:]
    share = {}
    for t in np.linspace(0.04, 0.96, 93):              # leave out the ends (the end nodes themselves)
        x, y = xa + t * (xb - xa), ya + t * (yb - ya)
        z = next((k for k, (x0, x1, y0, y1) in ZONES.items() if x0 <= x <= x1 and y0 <= y <= y1), "other")
        share[z] = share.get(z, 0) + 1 / 93
    return {k: v for k, v in sorted(share.items(), key=lambda kv: -kv[1]) if v >= 0.08}


KINDS = {"class": TT_CORE, "break": TT_BREAKS, "evening": [("19:10", "20:30")]}


def leave_pair_out_pred(Y, a, b):
    nodes = sorted(NODE_INFO); ni = {n: i for i, n in enumerate(nodes)}
    links = list(Y.columns)
    A = np.zeros((len(links), len(nodes)))
    for k, L in enumerate(links):
        p, q = node_pair(L); A[k, ni[p]] = 1; A[k, ni[q]] = 1
    keep = np.array([set(node_pair(L)) != {a, b} for L in links])
    Yv = Y.values; pred = np.full(len(Y), np.nan)
    for w in range(len(Y)):
        o = np.isfinite(Yv[w]) & keep
        if o.sum() < 30:
            continue
        Aw = A[o]
        u = np.linalg.solve(Aw.T @ Aw + np.eye(len(nodes)), Aw.T @ Yv[w, o])
        pred[w] = u[ni[a]] + u[ni[b]]
    return pred


def period_vals(s, d, m, days, spans_list):
    return {(day, i): s[(d == day) & (m >= hm(a)) & (m + 10 <= hm(b))].mean() for day in days for i, (a, b) in enumerate(spans_list, 1)}


MARGIN_F, MARGIN_R = 0.15, 0.10     # above the weekend max: fluctuation (log2) and reception (share)


def flag(scores, d, m, mF=MARGIN_F, mR=MARGIN_R):
    """scores: {pair: (floor, F, Rr)} -> one row per pair, kind (class/break/evening), day and slot."""
    rows = []
    for pair, (floor, F, Rr) in scores.items():
        for kind, spans in KINDS.items():
            ref_spans = TT_BREAKS if kind == "break" else TT_CORE      # weekend windows of the same length
            thrF = max(period_vals(F, d, m, WEEKEND, ref_spans).values()) + mF if F is not None else np.nan
            thrR = max(max(period_vals(Rr, d, m, WEEKEND, ref_spans).values()), 0.10) + mR if Rr is not None else np.nan
            fv = period_vals(F, d, m, CLASS_DAYS, spans) if F is not None else {}
            rv = period_vals(Rr, d, m, CLASS_DAYS, spans) if Rr is not None else {}
            for key in (fv or rv):
                f_ = fv.get(key, np.nan); r_ = rv.get(key, np.nan)
                between = (np.isfinite(f_) and f_ > thrF) or (np.isfinite(r_) and r_ > thrR)
                rows.append({"pair": pair, "floor": floor, "kind": kind, "day": key[0], "slot": key[1], "fluct": f_, "recv": r_,
                             "between": bool(between)})
    return pd.DataFrame(rows)


def shares(B):
    Sm = B.groupby(["pair", "kind"]).between.mean().unstack().rename(columns={"class": "share_class_periods", "break": "share_breaks",
                                                                               "evening": "share_evenings"})
    return Sm[["share_class_periods", "share_breaks", "share_evenings"]]


def spans_mask(m, d, spans, days):
    k = np.zeros(len(m), bool)
    for a, b in spans:
        k |= (m >= hm(a)) & (m + 10 <= hm(b))
    return k & np.isin(d, days)


def path_scores():
    """Per same-floor pair: the path table and the per-window scores {pair: (floor, fluct Series or None, recv Series or None)}."""
    Y, d, m, ref = window_ratios("cover")
    t, Xall = load_rssi()
    REC = Xall.notna().groupby(t.dt.floor("10min").values).mean()
    assert (REC.index == Y.index).all()
    eve = spans_mask(m, d, [("19:00", "20:30")], CLASS_DAYS)
    drop = REC[eve].median() - REC
    good_rx = [L for L in Xall.columns if REC[L][eve].mean() >= 0.5]
    day8_20 = (m >= 480) & (m < 1200)
    pairs = sorted({tuple(sorted(node_pair(L))) for L in Xall.columns if NODE_INFO[node_pair(L)[0]][0] == NODE_INFO[node_pair(L)[1]][0]})

    prow, scores = [], {}
    for a, b in pairs:
        floor = NODE_INFO[a][0]
        cr = crossing(a, b)
        dirs = [L for L in (f"{a}-{b}", f"{b}-{a}") if L in Xall.columns]
        fl, rc, used = [], [], []
        pred = None
        for L in dirs:
            if L in Y.columns:
                if pred is None:
                    pred = leave_pair_out_pred(Y, a, b)
                ok = np.isfinite(pred) & np.isfinite(Y[L].values)
                if ok.sum() > 200:
                    c = np.corrcoef(pred[ok], Y[L].values[ok])[0, 1]
                    if c >= 0.4:
                        k1, k0 = np.polyfit(pred[ok], Y[L].values[ok], 1)
                        fl.append(pd.Series(Y[L].values - (k0 + k1 * pred), index=Y.index)); used.append(f"{L} fluct (r={c:.2f})")
            if L in good_rx:
                p, q = node_pair(L)
                oa = [x for x in good_rx if node_pair(x)[0] == p and node_pair(x)[1] != q]
                ob = [x for x in good_rx if node_pair(x)[1] == q and node_pair(x)[0] != p]
                other = np.maximum(drop[oa].median(axis=1) if oa else 0, drop[ob].median(axis=1) if ob else 0)
                s = drop[L] - other
                dead = [day for day in DAYS if REC[L][(d == day) & day8_20].mean() < 0.02]
                s[np.isin(d, dead)] = np.nan
                wk = [v for v in period_vals(s, d, m, WEEKEND, TT_CORE).values()]
                if np.nanmax(wk) < 0.15:
                    rc.append(s); used.append(f"{L} recv" + (f" (outage days left out: {', '.join(x[5:] for x in dead)})" if dead else ""))
        F = pd.concat(fl, axis=1).mean(axis=1) if fl else None
        Rr = pd.concat(rc, axis=1).mean(axis=1) if rc else None
        cross_txt = ", ".join(f"{room_name(z, floor) if z != 'other' else 'walls/other'} {v:.0%}" for z, v in cr.items())
        prow.append({"pair": f"{a}-{b}", "floor": floor, "places": f"{PLACES[NODE_INFO[a][1]][0]} - {PLACES[NODE_INFO[b][1]][0]}",
                     "crosses": cross_txt, "crosses_classroom": any(z in CLASSROOMS for z in cr), "signals_used": "; ".join(used) or "none"})
        if F is not None or Rr is not None:
            scores[f"{a}-{b}"] = (floor, F, Rr)
    return pd.DataFrame(prow), scores, d, m


def main():
    pd.set_option("display.width", 220)
    Pth, scores, d, m = path_scores()
    B = flag(scores, d, m)
    Pth.round(3).to_csv(os.path.join(HERE, "t17_paths.csv"), index=False)
    B.round(4).to_csv(os.path.join(HERE, "t17_between.csv"), index=False)
    usable = Pth[Pth.signals_used != "none"]
    print(f"same-floor pairs: {len(Pth)}, usable: {len(usable)}")
    print(usable[["pair", "floor", "crosses", "signals_used"]].to_string(index=False)); print()
    Sm = shares(B).join(Pth.set_index("pair")[["floor", "crosses", "crosses_classroom"]])
    Sm = Sm.sort_values(["floor", "share_class_periods"], ascending=[True, False])
    Sm.round(3).to_csv(os.path.join(HERE, "t17_between_summary.csv"))
    print("share of class periods (25), breaks (25) and evenings 19:10-20:30 (5) with people between (11/23-27):")
    print(Sm.round(2).to_string()); print()
    for cc, g in Sm.groupby("crosses_classroom"):
        print(f"crosses a classroom = {cc}: {len(g)} pairs; median share in class {g.share_class_periods.median():.2f}, "
              f"in breaks {g.share_breaks.median():.2f}, in evenings {g.share_evenings.median():.2f}")
    print()
    # rooms with a node inside: is the path flagged more when t15 says the room has a class?
    lab = pd.read_csv(os.path.join(HERE, "t15_rooms.csv"))
    for room, pair in (("5251", "8-9"), ("5351", "11-13"), ("5451", "15-16")):
        q = B[(B.pair == pair) & (B.kind == "class")].merge(lab[lab.room == int(room)], left_on=["day", "slot"], right_on=["day", "period"])
        print(f"{room} ({pair}): path flagged in", {k: f"{int(v.sum())}/{len(v)}" for k, v in q.groupby("label").between})
    print()
    # robustness: margins halved and doubled
    V = {"x1": Sm[["share_class_periods", "share_breaks", "share_evenings"]]}
    for k in (0.5, 2):
        V[f"x{k}"] = shares(flag(scores, d, m, MARGIN_F * k, MARGIN_R * k))
    Vt = pd.concat(V, axis=1)
    Vt.columns = [f"{c.split('_')[1]}_{v}" for v, c in Vt.columns]
    Vt = Vt[sorted(Vt.columns, key=lambda c: (["class", "breaks", "evenings"].index(c.split("_")[0]), c))]
    Vt.round(2).to_csv(os.path.join(HERE, "t17_between_variants.csv"))
    print("margins x0.5 / x1 / x2 (share of class periods, breaks, evenings):")
    print(Vt.loc[Sm.index].round(2).to_string()); print()
    # per period: which pairs (and rooms) have people between
    for day in CLASS_DAYS:
        line = []
        for k in range(1, 6):
            q = B[(B.day == day) & (B.kind == "class") & (B.slot == k) & B.between].pair.tolist()
            line.append(f"P{k}: {' '.join(q) if q else '-'}")
        print(day[5:], " | ".join(line))
    plot_map(Pth, Sm)
    plot_periods(B, Sm)


SHORT = {"4F room (no number)": "(no number)"}


def plot_map(Pth, Sm):
    cols = (("share_class_periods", "Class periods (25)"), ("share_breaks", "Breaks (25)"), ("share_evenings", "Evenings 19:10-20:30 (5)"))
    fig, axes = plt.subplots(3, 3, figsize=(14, 7.2), sharex=True, sharey=True)
    norm = Normalize(0, 1)
    dead = Pth[Pth.signals_used == "none"]
    for i, f in enumerate((4, 3, 2)):
        for j, (col, title) in enumerate(cols):
            ax = axes[i, j]
            for z, (x0, x1, y0, y1) in ZONES.items():
                cls = z in CLASSROOMS
                ax.add_patch(plt.Rectangle((x0, -y1), x1 - x0, y1 - y0, facecolor="#f4f4f4" if cls else "none",
                                           edgecolor=AXIS, lw=0.6, ls="-" if cls else ":", zorder=0))
                if cls:
                    nm = room_name(z, f)
                    ax.text((x0 + x1) / 2, -(y0 + y1) / 2, SHORT.get(nm, nm), ha="center", va="center", fontsize=6.5, color=INK2, zorder=5,
                            bbox=dict(facecolor="#f4f4f4", edgecolor="none", pad=0.6, alpha=0.85))
            for _, r in dead[dead.floor == f].iterrows():
                a, b = map(int, r.pair.split("-"))
                xa, ya = NODE_INFO[a][2:]; xb, yb = NODE_INFO[b][2:]
                ax.plot([xa, xb], [-ya, -yb], color=AXIS, lw=0.7, ls=(0, (2, 2)), zorder=1)
            for _, r in Sm[Sm.floor == f].sort_values(col).iterrows():
                a, b = map(int, r.name.split("-"))
                v = r[col]
                if not np.isfinite(v):
                    continue
                xa, ya = NODE_INFO[a][2:]; xb, yb = NODE_INFO[b][2:]
                ax.plot([xa, xb], [-ya, -yb], color=SEQ(norm(0.12 + 0.88 * v)), lw=0.8 + 4 * v, zorder=2, solid_capstyle="round")
            for n, (fl, p, x, y) in NODE_INFO.items():
                if fl == f:
                    ax.scatter([x], [-y], s=120, color="white", edgecolor=INK2, lw=0.7, zorder=6)
                    ax.text(x, -y, str(n), ha="center", va="center", fontsize=6.5, zorder=7)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=9.5)
            if j == 0:
                ax.text(-0.01, 0.5, f"{f}F", transform=ax.transAxes, ha="right", va="center", fontsize=11)
    axes[0, 0].set_xlim(-215, 270); axes[0, 0].set_ylim(-60, 115)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("share with people between the two nodes"); cb.outline.set_visible(False)
    fig.text(0.45, 0.03, "Lines: node pairs (same floor) with a usable signal; colour and width = share of class periods, breaks or evenings "
             "in which the pair changes more than its two end nodes explain (weekdays 11/23-27).\nGrey dashed: no usable link between the two "
             "nodes. Grey boxes: classrooms; dotted: corridors, stairs, labs - outlines read off the installation map by eye (approximate).",
             ha="center", fontsize=7.5, color=INK2)
    save(fig, "fig_between_map")


def plot_periods(B, Sm):
    order = []
    for f in (2, 3, 4):
        g = Sm[Sm.floor == f]
        order += [(f, p) for p in g.index]
    ncol = len(CLASS_DAYS) * 6
    fig, ax = plt.subplots(figsize=(11.5, 0.26 * len(order) + 1.4))
    for i, (f, pair) in enumerate(order):
        cr = Sm.loc[pair, "crosses"]
        for j, day in enumerate(CLASS_DAYS):
            for k in range(1, 6):
                r = B[(B.pair == pair) & (B.kind == "class") & (B.day == day) & (B.slot == k)]
                on = bool(r.between.iloc[0]) if len(r) else False
                ax.add_patch(plt.Rectangle((j * 6 + k - 1, i), 0.92, 0.86, facecolor=SEQ(0.75) if on else "#f2f2f2", edgecolor="none"))
            r = B[(B.pair == pair) & (B.kind == "evening") & (B.day == day)]
            on = bool(r.between.iloc[0]) if len(r) else False
            ax.add_patch(plt.Rectangle((j * 6 + 5, i), 0.6, 0.86, facecolor=C2 if on else "#f2f2f2", edgecolor="none"))
        lab = ", ".join(x for x in cr.split(", ") if not x.startswith("walls"))
        ax.text(-0.3, i + 0.43, f"{f}F  {pair}", ha="right", va="center", fontsize=7.5)
        ax.text(ncol + 0.2, i + 0.43, lab.replace("4F room (no number)", "no-number room"), ha="left", va="center", fontsize=6.5, color=INK2)
    for j, day in enumerate(CLASS_DAYS):
        ax.text(j * 6 + 2.8, -0.3, DOW[day], ha="center", va="bottom", fontsize=8.5)
        for k in range(1, 6):
            ax.text(j * 6 + k - 0.54, len(order) + 0.1, f"P{k}", ha="center", va="top", fontsize=6.5, color=INK2)
        ax.text(j * 6 + 5.3, len(order) + 0.1, "eve", ha="center", va="top", fontsize=6, color=C2)
    for i in range(1, len(order)):
        if order[i][0] != order[i - 1][0]:
            ax.axhline(i - 0.07, color=AXIS, lw=0.6)
    ax.set_xlim(-0.1, ncol + 9); ax.set_ylim(len(order) + 0.8, -0.8); ax.axis("off")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.07)
    fig.text(0.42, 0.01, "Blue = people between the two nodes in the period core (more change than the two end nodes explain); orange = the "
             "same on the weekday evening 19:10-20:30 (no class).\nRight: what the line between the two nodes crosses (share of its length; "
             "approximate outlines). A pair flagged in the evening as well is busy all day (labs, corridor), not only in class.",
             ha="center", fontsize=7.5, color=INK2)
    save(fig, "fig_between_periods")


if __name__ == "__main__":
    main()
