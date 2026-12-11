# -*- coding: utf-8 -*-
"""
Task 13: WHERE the activity is - per-node usage by class period, and a node layout estimated from RSSI.  (RSSI only)

1) Usage per node and period. For each of the 123 links, the SD in each clock-aligned 10-min window (common.window_stats) is
   divided by the median of that link's 10-min SD over weekend daytime (floor 0.3 dB): 1 = as calm as the weekend.
   A node's value is the median over the links it is part of (sender or receiver). For 11/23-27 and each period P1-P5,
   the windows lying fully inside the period core (t8) are averaged. Spread = max/min over the 25 day-periods.
2) Node layout. The night (0-6 h) median RSSI of every node pair (both directions averaged; all 212 links, missing pairs set
   to -105 dBm) is turned into a relative distance with a log-distance path-loss model, d = 10^((-45 - RSSI) / (10 n)), n = 3,
   and placed in 2-D with metric MDS (8 starts). Check: mean distance within the six stacks / mean distance overall, with a
   permutation test (stacks shuffled 10,000 times) and the same ratio for n = 2, 4 and missing = -100, -110 dBm.
   Node numbers in stacks come from the experiment plan; their positions in the building are NOT known, so the layout shows
   radio closeness only. Movement ratio and occupancy ratio per node are taken from t8_nodes.csv.

Outputs: t13_node_period_usage.csv, t13_node_layout.csv, fig_node_areas.(pdf|png)
"""
import warnings
from mlfeat import *
from sklearn.manifold import MDS
from matplotlib.colors import Normalize

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
ORDER = [n for s in STACKS.values() for n in s]


def usage():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    mu, va, sd, cnt, _ = window_stats(t, X, "10min", 5)
    idx = sd.index
    d = np.asarray(idx.strftime("%Y-%m-%d")); m = np.asarray(idx.hour * 60 + idx.minute)
    cat = category(idx)
    R = sd / sd[cat == "weekend_day"].median().clip(lower=0.3)
    NR = pd.DataFrame({n: R[[L for L in X.columns if n in node_pair(L)]].median(axis=1) for n in ORDER})
    cols = {}
    for dd in HOLIDAY + WEEKDAY:
        for k, (a, b) in enumerate(TT_CORE, 1):
            msk = (d == dd) & (m >= hm(a)) & (m + 10 <= hm(b))
            cols[f"{dd[5:]} P{k}"] = NR[msk].mean()
    M = pd.DataFrame(cols).loc[ORDER]
    out = M.copy()
    out.insert(0, "stack", [stack_of(n) for n in ORDER])
    out["mean_all_periods"] = M.mean(axis=1)
    out["min"] = M.min(axis=1); out["max"] = M.max(axis=1); out["max_over_min"] = M.max(axis=1) / M.min(axis=1)
    out["weekend_day_mean"] = NR[cat == "weekend_day"].mean()
    out["night_mean"] = NR[cat == "night"].mean()
    out.index.name = "node"
    out.round(3).to_csv(os.path.join(HERE, "t13_node_period_usage.csv"))
    return M, out


def distances(t, Xall, n_exp=3.0, floor=-105.0):
    nodes = ORDER
    ix = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    R = np.full((n, n), np.nan)
    night = np.asarray(pd.DatetimeIndex(t).hour < 6)
    for L in Xall.columns:
        a, b = node_pair(L)
        v = Xall[L].values[night]
        if np.isfinite(v).any():
            R[ix[a], ix[b]] = np.nanmedian(v)
    S = np.nanmean(np.stack([R, R.T]), axis=0)
    observed = int(np.isfinite(S[np.triu_indices(n, 1)]).sum())
    S = np.where(np.isfinite(S), S, floor)
    D = 10 ** ((-45 - S) / (10 * n_exp))
    np.fill_diagonal(D, 0)
    return D, observed


def within_ratio(Y, groups):
    dist = np.linalg.norm(Y[:, None] - Y[None], axis=2)
    iu = np.triu_indices(len(Y), 1)
    same = (groups[:, None] == groups[None])[iu]
    return dist[iu][same].mean() / dist[iu].mean()


def layout():
    t, Xall = load_rssi()
    groups = np.array([stack_of(n) for n in ORDER])
    rng = np.random.default_rng(0)
    res = {}
    for n_exp, floor in [(3.0, -105.0), (2.0, -105.0), (4.0, -105.0), (3.0, -100.0), (3.0, -110.0)]:
        D, observed = distances(t, Xall, n_exp, floor)
        mds = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8, normalized_stress="auto", metric=True)
        Y = mds.fit_transform(D)
        r = within_ratio(Y, groups)
        perm = np.array([within_ratio(Y, rng.permutation(groups)) for _ in range(10000)])
        res[(n_exp, floor)] = (Y, r, (np.sum(perm <= r) + 1) / (len(perm) + 1), mds.stress_, observed)
    for (n_exp, floor), (Y, r, p, st, obs) in res.items():
        print(f"layout n={n_exp:.0f} missing={floor:.0f} dBm: pairs observed {obs}/153, stress {st:.3f}, "
              f"within-stack / overall distance {r:.3f}, permutation p = {p:.4f}")
    Y = res[(3.0, -105.0)][0]
    Y = Y - Y.mean(axis=0)
    nodes = pd.read_csv(os.path.join(HERE, "t8_nodes.csv")).set_index("node")
    L = pd.DataFrame({"node": ORDER, "stack": groups, "x": Y[:, 0], "y": Y[:, 1]})
    c = L[["x", "y"]].values
    L["distance_from_centre"] = np.linalg.norm(c, axis=1)
    L["movement_ratio"] = nodes.loc[ORDER, "movement_ratio"].values
    L["occupancy_ratio"] = nodes.loc[ORDER, "occupancy_ratio"].values
    L.round(3).to_csv(os.path.join(HERE, "t13_node_layout.csv"), index=False)
    S = L.groupby("stack")[["x", "y", "distance_from_centre", "movement_ratio", "occupancy_ratio"]].mean()
    print(S.round(2).to_string())
    from scipy.stats import spearmanr
    rho, p = spearmanr(L.distance_from_centre, L.movement_ratio)
    print(f"Spearman(distance from layout centre, movement ratio) over 18 nodes: rho = {rho:.2f}, p = {p:.3f}")
    return L


def plot(M, L):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.9, 1]})
    V = M.values
    im = a1.imshow(V, aspect="auto", cmap=SEQ, vmin=1, vmax=3, interpolation="nearest")
    a1.set_yticks(range(len(M))); a1.set_yticklabels([f"{n} ({stack_of(n)})" for n in M.index], fontsize=7.5)
    a1.set_xticks(range(M.shape[1])); a1.set_xticklabels([c.split()[1] for c in M.columns], fontsize=7)
    for j, dd in enumerate(HOLIDAY + WEEKDAY):
        a1.text(j * 5 + 2, -0.9, pd.Timestamp(dd).strftime("%m/%d %a"), ha="center", va="bottom", fontsize=8, color=INK2)
        if j:
            a1.axvline(j * 5 - 0.5, color="white", lw=2)
    for i in range(3, len(M), 3):
        a1.axhline(i - 0.5, color="white", lw=2)
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            a1.text(j, i, f"{V[i, j]:.1f}", ha="center", va="center", fontsize=5.5, color="white" if V[i, j] > 2.2 else INK)
    for sp in a1.spines.values():
        sp.set_visible(False)
    a1.tick_params(length=0)
    cb = fig.colorbar(im, ax=a1, fraction=0.03, pad=0.01); cb.set_label("10-min SD / weekend daytime SD"); cb.outline.set_visible(False)
    a1.set_title("A  Activity per node in each class period (core), 1 = like the weekend", loc="left", fontsize=9, pad=22)

    for s, nodes in STACKS.items():
        P = L.set_index("node").loc[list(nodes)]
        a2.plot(np.r_[P.x, P.x.iloc[0]], np.r_[P.y, P.y.iloc[0]], color=AXIS, lw=0.8, zorder=1)
        c = np.array([P.x.mean(), P.y.mean()])
        u = c / np.linalg.norm(c) if np.linalg.norm(c) > 20 else np.array([-1.0, 0.0])     # label outside the triangle
        a2.text(*(c + 15 * u), s, ha="center", va="center", fontsize=8, color=INK2, fontweight="bold", zorder=1)
        a2.plot(*(c + 22 * u), alpha=0)                                                  # keep the label inside the axes
    norm = Normalize(1.0, 2.0)
    sc = a2.scatter(L.x, L.y, c=L.movement_ratio, cmap=SEQ, norm=norm, s=110, edgecolor=INK2, lw=0.5, zorder=2)
    for _, r in L.iterrows():
        a2.text(r.x, r.y, str(int(r.node)), ha="center", va="center", fontsize=6.5,
                color="white" if r.movement_ratio > 1.6 else INK, zorder=3)
    a2.set_aspect("equal", adjustable="datalim")
    a2.set_xticks([]); a2.set_yticks([])
    for sp in a2.spines.values():
        sp.set_visible(False)
    cb2 = fig.colorbar(sc, ax=a2, fraction=0.04, pad=0.01); cb2.set_label("Movement ratio (break / class, t8)"); cb2.outline.set_visible(False)
    a2.set_title("B  Node layout from night RSSI (MDS)", loc="left", fontsize=9, pad=22)
    fig.text(0.5, -0.03, "B: relative radio distance only (log-distance model, n = 3); real positions in the building are unknown. "
             "Grey triangles join the three nodes of each stack.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig_node_areas")


def main():
    M, out = usage()
    pd.set_option("display.width", 300)
    print(out.round(2).to_string()); print()
    L = layout()
    print(L.round(2).to_string(index=False))
    plot(M, L)


if __name__ == "__main__":
    main()
