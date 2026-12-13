# -*- coding: utf-8 -*-
"""
Task 2: DBSCAN clustering of the 10-min windows, without / with Isolation Forest.  (RSSI only; no environment data)

Windows and links as in t1 (1,008 windows of 10 min, 123 links with RSSI in >= 90 % of samples).
Isolation Forest (as in the other project's analysis): IsolationForest(contamination=0.05, random_state=42) on the 16,800 samples
of 36 s x 123 links. IF cannot take NaN, so for the detection only, gaps are filled per link with the previous value
(the first values with the next one). The flagged samples (5 % = 840) are then handled in two ways:
  IF_drop : the flagged samples are left out of the window statistics (set to NaN). Windows are fixed clock intervals,
            so leaving samples out does not join distant times (the problem of the other project's windows does not arise).
  IF_ffill: the flagged samples take the previous value of the same link (as the other project's final clustering).
Features per window (StandardScaler over all windows, column-wise):
  mean+var : mean and variance (n-1) of each link (246-D), as in the other project's clustering
  var      : variance only (123-D), i.e. only the fluctuation
  A window-link cell with < 5 valid samples is set to the median of that column.
DBSCAN: min_samples = 6 (a cluster needs at least 1 h of windows). eps from the distance to the 6th nearest neighbour:
  knee (main; the point of the sorted curve farthest below the chord, Kneedle) and, for sensitivity, its 50/80/90/95 %
  quantiles. DBSCAN is deterministic: one run, no SD.
There is no ground truth. The clusters are read against the proxy time categories of t1 and against the calendar day.
NMI(day) is computed on the non-noise windows only (as the other project's DBSCAN).

Outputs: t2_if_outliers_by_category.csv, t2_if_outliers_by_day_hour.csv, t2_dbscan_summary.csv,
t2_cluster_composition.csv, t2_labels_knee.csv, t2_kdist.csv, fig_dbscan_timeline.pdf/png
"""
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import normalized_mutual_info_score

MIN_SAMPLES = 6
EPS_RULES = ["knee", "q50", "q80", "q90", "q95"]


def knee(d):
    d = np.sort(d); x = np.linspace(0, 1, len(d)); y = (d - d[0]) / (d[-1] - d[0])
    return float(d[np.argmax(x - y)])


def features(t, X, kind):
    mu, va, _, _, _ = window_stats(t, X)
    F = pd.concat([mu, va], axis=1) if kind == "mean+var" else va
    F = F.fillna(F.median())
    return F.index, StandardScaler().fit_transform(F.values)


def main():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    # ---------- Isolation Forest on the 36-s samples ----------
    out = IsolationForest(contamination=0.05, random_state=42).fit_predict(X.ffill().bfill().values) == -1
    cs = category(t.values)
    oc = pd.DataFrame({"category": cs, "outlier": out}).groupby("category").outlier.agg(samples="size", outliers="sum")
    oc["outlier_rate"] = oc.outliers / oc.samples; oc["share_of_all_outliers"] = oc.outliers / out.sum()
    oc = oc.reindex(CATS); oc.round(4).to_csv(os.path.join(HERE, "t2_if_outliers_by_category.csv"))
    odh = pd.DataFrame({"day": t.dt.strftime("%Y-%m-%d"), "hour": t.dt.hour, "o": out}).pivot_table(index="day", columns="hour", values="o", aggfunc="sum")
    odh.to_csv(os.path.join(HERE, "t2_if_outliers_by_day_hour.csv"))
    print(f"IF outliers: {out.sum()} of {len(out)} samples\n", oc.round(3).to_string())

    XD = X.copy(); XD[out] = np.nan                          # IF_drop
    XF = X.copy(); XF[out] = np.nan                          # IF_ffill: only the flagged samples are filled
    filled = XF.ffill().bfill(); XF[out] = filled[out]
    versions = {"noIF": X, "IF_drop": XD, "IF_ffill": XF}

    rows, comp, labels, kd = [], [], {}, {}
    for vname, Xv in versions.items():
        for kind in ("mean+var", "var"):
            idx, Z = features(t, Xv, kind)
            cat = category(idx); day = idx.strftime("%Y-%m-%d")
            d6 = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(Z).kneighbors(Z)[0][:, -1]   # 6th neighbour incl. itself, as DBSCAN counts it
            kd[f"{vname}|{kind}"] = np.sort(d6)
            eps_all = {"knee": knee(d6), **{f"q{q}": float(np.quantile(d6, q / 100)) for q in (50, 80, 90, 95)}}
            for rule in EPS_RULES:
                eps = eps_all[rule]
                p = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit_predict(Z)
                noise = p == -1; cl = sorted([c for c in set(p) if c != -1], key=lambda c: -(p == c).sum())
                sizes = [int((p == c).sum()) for c in cl]
                r = {"IF": vname, "features": kind, "dim": Z.shape[1], "eps_rule": rule, "eps": round(eps, 3),
                     "n_clusters": len(cl), "noise_ratio": noise.mean(), "largest_cluster": sizes[0] if sizes else 0,
                     "cluster_sizes": " ".join(map(str, sizes[:10])) + (" ..." if len(sizes) > 10 else ""),
                     **{f"noise_rate_{c}": noise[cat == c].mean() for c in CATS},
                     "NMI_day_nonnoise": normalized_mutual_info_score(day[~noise], p[~noise]) if (~noise).sum() > 1 and len(cl) > 1 else 0.0}
                rows.append(r)
                if rule in ("knee", "q50"):
                    for rank, c in enumerate(cl):
                        mm = p == c
                        dd = pd.Series(day[mm]).value_counts()
                        comp.append({"IF": vname, "features": kind, "eps_rule": rule, "cluster": rank, "size": int(mm.sum()),
                                     **{f"share_{k}": float(np.mean(cat[mm] == k)) for k in CATS},
                                     "main_day": dd.index[0], "main_day_share": dd.iloc[0] / mm.sum()})
                    comp.append({"IF": vname, "features": kind, "eps_rule": rule, "cluster": "noise", "size": int(noise.sum()),
                                 **{f"share_{k}": float(np.mean(cat[noise] == k)) if noise.any() else np.nan for k in CATS},
                                 "main_day": pd.Series(day[noise]).value_counts().index[0] if noise.any() else "",
                                 "main_day_share": pd.Series(day[noise]).value_counts().iloc[0] / noise.sum() if noise.any() else np.nan})
                if rule == "knee":
                    # relabel: clusters by size rank (0 = largest), noise = -1
                    labels[f"{vname}|{kind}"] = np.array([-1 if v == -1 else cl.index(v) for v in p])
    summ = pd.DataFrame(rows)
    summ.round(4).to_csv(os.path.join(HERE, "t2_dbscan_summary.csv"), index=False)
    pd.DataFrame(comp).round(4).to_csv(os.path.join(HERE, "t2_cluster_composition.csv"), index=False)
    L = pd.DataFrame(labels, index=idx); L.insert(0, "category", category(idx)); L.index.name = "window_start"
    L.to_csv(os.path.join(HERE, "t2_labels_knee.csv"))
    pd.DataFrame(kd).to_csv(os.path.join(HERE, "t2_kdist.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summ[["IF", "features", "eps_rule", "eps", "n_clusters", "noise_ratio", "noise_rate_weekday_day", "noise_rate_holiday1123_day",
                "noise_rate_weekend_day", "noise_rate_night", "noise_rate_other", "NMI_day_nonnoise", "cluster_sizes"]].round(3).to_string(index=False))

    # ---------- figure: activity, IF outliers, DBSCAN (knee) over the week ----------
    act = pd.read_csv(os.path.join(HERE, "t1_windows.csv"), parse_dates=["window_start"]).set_index("window_start").activity_median_sd_dB
    ow = pd.Series(out, index=t.dt.floor(WIN).values).groupby(level=0).sum()
    keys = list(labels)
    fig, axes = plt.subplots(2 + len(keys), 1, figsize=(7.4, 1.0 + 0.32 * len(keys) + 2.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.4] + [0.45] * len(keys), "hspace": 0.18})
    x = np.arange(len(idx))
    axes[0].plot(x, act.reindex(idx).values, color=C1, lw=1.0)
    axes[0].set_ylabel("Median SD\n[dB]", fontsize=8); axes[0].yaxis.grid(True, color=GRID, lw=0.6); axes[0].set_axisbelow(True)
    axes[0].set_title("Fluctuation (t1), IF outliers and DBSCAN clusters (eps = knee, min_samples = 6), 10-min windows", loc="left", fontsize=9.5)
    axes[1].bar(x, ow.reindex(idx).fillna(0).values, width=1.0, color=C2, linewidth=0)
    axes[1].set_ylabel("IF outliers\nper window", fontsize=8); axes[1].yaxis.grid(True, color=GRID, lw=0.6); axes[1].set_axisbelow(True)
    cmap = {0: C1, 1: C3, 2: "#6a4ce2"}
    for ax, k in zip(axes[2:], keys):
        lab = labels[k]
        col = [C2 if v == -1 else cmap.get(v, "#c2c2c2") for v in lab]
        ax.bar(x, np.ones(len(x)), width=1.0, color=col, linewidth=0)
        ax.set_yticks([]); ax.set_ylim(0, 1)
        ax.set_ylabel(k.replace("|", "\n"), rotation=0, ha="right", va="center", fontsize=7, color=INK2)
        for s in ("left", "bottom"): ax.spines[s].set_visible(False)
    for ax in axes:
        for b in range(0, len(idx) + 1, 144):
            ax.axvline(b - 0.5, color="#ffffff" if ax in axes[2:] else AXIS, lw=1.2 if ax in axes[2:] else 0.6)
    days = pd.DatetimeIndex(idx).normalize().unique()
    axes[-1].set_xticks(np.arange(len(days)) * 144 + 72, [d.strftime("%m/%d %a") for d in days])
    for ax in axes:
        ax.tick_params(axis="x", length=0)
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(color=C1, label="largest cluster"), Patch(color=C3, label="2nd cluster"),
                             Patch(color="#6a4ce2", label="3rd cluster"), Patch(color="#c2c2c2", label="other clusters"),
                             Patch(color=C2, label="noise")], ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.9))
    save(fig, "fig_dbscan_timeline")


if __name__ == "__main__":
    main()
