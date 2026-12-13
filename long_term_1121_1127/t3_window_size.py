# -*- coding: utf-8 -*-
"""
Task 3: does the result depend on the window length?  (RSSI only; no environment data)

Window lengths: 3, 5, 10 (t1/t2), 15, 20, 30, 60 min (clock-aligned, non-overlapping; all divide one day).
A 3-min window holds 5 samples of 36 s, so a cell needs >= 3 valid samples there (>= 5 for the other lengths).
Everything else as in t1 / t2: 123 links, SD/variance with n-1, the same proxy time categories (window start time),
IsolationForest(contamination=0.05, random_state=42) on the 36-s samples (independent of the window), IF_drop / IF_ffill,
features mean+var and var, StandardScaler, DBSCAN with eps = knee of the k-th neighbour distance (k = min_samples).
min_samples:
  "1h"    : the number of windows in 1 h, at least 3 (the other project's value) -> 3 min: 20, 5: 12, 10: 6, 15: 4, 20/30/60: 3
  "fixed6": 6 for every length (as t2)
Outputs: t3_fluctuation_by_window.csv, t3_dbscan_by_window.csv, fig_window_size.pdf/png
"""
from common import *
from t1_fluctuation import auc
from t2_dbscan import knee
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import normalized_mutual_info_score

WINDOWS_MIN = [3, 5, 10, 15, 20, 30, 60]


def main():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    out = IsolationForest(contamination=0.05, random_state=42).fit_predict(X.ffill().bfill().values) == -1
    XD = X.copy(); XD[out] = np.nan
    XF = X.copy(); XF[out] = np.nan; filled = XF.ffill().bfill(); XF[out] = filled[out]
    versions = {"noIF": X, "IF_drop": XD, "IF_ffill": XF}

    frows, drows = [], []
    for W in WINDOWS_MIN:
        win = f"{W}min"; mv = 3 if W == 3 else MIN_VALID
        # ---------- fluctuation (no IF) ----------
        mu, va, sd, cnt, _ = window_stats(t, X, win, mv)
        cat = category(sd.index); act = sd.median(axis=1).values
        m = {c: cat == c for c in CATS}
        la = np.array([auc(sd[L].values[m["weekday_day"]], sd[L].values[m["weekend_day"]]) for L in X.columns])
        frows.append({"window_min": W, "windows": len(sd), "samples_per_window": round(W * 60 / 36, 1),
                      "nan_cells_share": float(sd.isna().values.mean()),
                      **{f"activity_{c}": float(np.nanmedian(act[m[c]])) for c in CATS[:4]},
                      "activity_AUC_weekday_vs_weekend": auc(act[m["weekday_day"]], act[m["weekend_day"]]),
                      "activity_AUC_weekday_vs_night": auc(act[m["weekday_day"]], act[m["night"]]),
                      "activity_AUC_1123_vs_weekend": auc(act[m["holiday1123_day"]], act[m["weekend_day"]]),
                      "activity_AUC_1123_vs_weekday": auc(act[m["holiday1123_day"]], act[m["weekday_day"]]),
                      "links_median_AUC_weekday_vs_weekend": float(np.nanmedian(la)),
                      "links_AUC_ge_0.8": int((la >= 0.8).sum()), "links_AUC_ge_0.9": int((la >= 0.9).sum())})
        # ---------- DBSCAN ----------
        for vname, Xv in versions.items():
            mu, va, _, _, _ = window_stats(t, Xv, win, mv)
            idx = mu.index; cat = category(idx); day = idx.strftime("%Y-%m-%d")
            for kind in ("mean+var", "var"):
                F = pd.concat([mu, va], axis=1) if kind == "mean+var" else va
                Z = StandardScaler().fit_transform(F.fillna(F.median()).values)
                for rule, ms in (("1h", max(3, round(60 / W))), ("fixed6", 6)):
                    if rule == "fixed6" and ms == max(3, round(60 / W)):
                        continue                      # same as "1h" (10 min)
                    d = NearestNeighbors(n_neighbors=ms).fit(Z).kneighbors(Z)[0][:, -1]
                    eps = knee(d)
                    p = DBSCAN(eps=eps, min_samples=ms).fit_predict(Z)
                    noise = p == -1; cl = sorted([c for c in set(p) if c != -1], key=lambda c: -(p == c).sum())
                    drows.append({"window_min": W, "windows": len(idx), "IF": vname, "features": kind, "dim": Z.shape[1],
                                  "min_samples_rule": rule, "min_samples": ms, "eps_knee": round(eps, 3),
                                  "n_clusters": len(cl), "noise_ratio": noise.mean(),
                                  **{f"noise_rate_{c}": noise[cat == c].mean() for c in CATS},
                                  "NMI_day_nonnoise": normalized_mutual_info_score(day[~noise], p[~noise]) if len(cl) > 1 else 0.0,
                                  "cluster_sizes": " ".join(str(int((p == c).sum())) for c in cl[:8]) + (" ..." if len(cl) > 8 else "")})
        print("window", W, "min done", flush=True)

    F_ = pd.DataFrame(frows); D_ = pd.DataFrame(drows)
    F_.round(4).to_csv(os.path.join(HERE, "t3_fluctuation_by_window.csv"), index=False)
    D_.round(4).to_csv(os.path.join(HERE, "t3_dbscan_by_window.csv"), index=False)
    pd.set_option("display.width", 250)
    print(F_.round(3).to_string(index=False))
    print(D_[D_.min_samples_rule == "1h"][["window_min", "IF", "features", "min_samples", "eps_knee", "n_clusters", "noise_ratio",
          "noise_rate_weekday_day", "noise_rate_holiday1123_day", "noise_rate_weekend_day", "noise_rate_night", "noise_rate_other",
          "NMI_day_nonnoise"]].round(3).to_string(index=False))
    print(D_[D_.min_samples_rule == "fixed6"][["window_min", "IF", "features", "eps_knee", "n_clusters", "noise_rate_weekday_day",
          "noise_rate_weekend_day", "noise_rate_night", "NMI_day_nonnoise"]].round(3).to_string(index=False))

    # ---------- figure ----------
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    ax.plot(F_.window_min, F_.activity_AUC_weekday_vs_weekend, color=C1, lw=1.5, marker="o", ms=4, label="Activity index (all links)")
    ax.plot(F_.window_min, F_.links_median_AUC_weekday_vs_weekend, color=C2, lw=1.5, marker="o", ms=4, label="Single link (median of 123)")
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("AUC, weekday day vs weekend day"); ax.set_title("(a) Fluctuation", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="lower right")
    cols = {"noIF": C1, "IF_drop": C2, "IF_ffill": C3}
    for ax, kind, ttl in ((axes[1], "var", "(b) DBSCAN, variance only"), (axes[2], "mean+var", "(c) DBSCAN, mean + variance")):
        sub = D_[(D_.features == kind) & (D_.min_samples_rule == "1h")]
        for v, c in cols.items():
            s = sub[sub.IF == v]
            ax.plot(s.window_min, 100 * s.noise_rate_weekday_day, color=c, lw=1.5, marker="o", ms=4, label=f"{v}: weekday day")
            ax.plot(s.window_min, 100 * s.noise_rate_weekend_day, color=c, lw=1.0, ls="--", marker="o", ms=3, mfc="white", label=f"{v}: weekend day")
        ax.set_ylim(-3, 103); ax.set_ylabel("Windows judged noise [%]"); ax.set_title(ttl, loc="left", fontsize=9.5)
    axes[2].legend(fontsize=6.8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks(WINDOWS_MIN, [str(w) for w in WINDOWS_MIN]); ax.minorticks_off()
        ax.set_xlabel("Window length [min]"); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.suptitle("Effect of the window length (DBSCAN: eps = knee, min_samples = windows in 1 h, at least 3)", x=0.01, ha="left", fontsize=10, y=1.03)
    save(fig, "fig_window_size")


if __name__ == "__main__":
    main()
