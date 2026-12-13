# -*- coding: utf-8 -*-
"""
Task 4: DBSCAN results in the layout of the other project's table (window x features x IF; ARI/NMI, clusters, noise ratio).

Same runs as t3 (min_samples = windows in 1 h, at least 3; eps = knee), window lengths 3-60 min (non-overlapping).
There is no ground truth, so ARI/NMI are computed against a PROXY label on part of the windows:
  active = weekday daytime (11/24-27, 9:00-18:00)      quiet = weekend daytime (11/21-22, 9:00-18:00) + night (0:00-6:00, all days)
  11/23 (holiday with weekday-like activity) and the other hours (6-9, 18-24) are clustered but not scored.
Noise is the result of interest here (active windows become noise), so for ARI/NMI the noise windows are one more group
(label -1). For reference, the other project's way (noise windows left out) is also stored (ARI_excl_noise / NMI_excl_noise).
Clusters = number of clusters without noise. Noise ratio = share of all windows that are noise.
"With IF": IF_ffill (as the other project's final tables) in t4_table_dbscan_ffill.tex, IF_drop in t4_table_dbscan_drop.tex.

Outputs: t4_dbscan_table.csv, t4_table_dbscan_ffill.tex, t4_table_dbscan_drop.tex
"""
from common import *
from t2_dbscan import knee
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI

WINDOWS_MIN = [3, 5, 10, 15, 20, 30, 60]
FEATS = [("var", "Variance (123-D)"), ("mean+var", "Mean + variance (246-D)")]


def main():
    t, Xall = load_rssi()
    X, _ = select_links(Xall)
    out = IsolationForest(contamination=0.05, random_state=42).fit_predict(X.ffill().bfill().values) == -1
    XD = X.copy(); XD[out] = np.nan
    XF = X.copy(); XF[out] = np.nan; filled = XF.ffill().bfill(); XF[out] = filled[out]
    versions = {"noIF": X, "IF_drop": XD, "IF_ffill": XF}
    rows = []
    for W in WINDOWS_MIN:
        win = f"{W}min"; mv = 3 if W == 3 else MIN_VALID; ms = max(3, round(60 / W))
        for vname, Xv in versions.items():
            mu, va, _, _, _ = window_stats(t, Xv, win, mv)
            cat = category(mu.index)
            scored = np.isin(cat, ["weekday_day", "weekend_day", "night"])
            truth = np.where(cat == "weekday_day", 1, 0)[scored]
            for kind, _ in FEATS:
                F = pd.concat([mu, va], axis=1) if kind == "mean+var" else va
                Z = StandardScaler().fit_transform(F.fillna(F.median()).values)
                d = NearestNeighbors(n_neighbors=ms).fit(Z).kneighbors(Z)[0][:, -1]
                eps = knee(d)
                p = DBSCAN(eps=eps, min_samples=ms).fit_predict(Z)
                ps = p[scored]; keep = ps != -1
                rows.append({"window_min": W, "IF": vname, "features": kind, "min_samples": ms, "eps_knee": round(eps, 3),
                             "windows": len(p), "scored_windows": int(scored.sum()), "scored_active": int(truth.sum()),
                             "ARI": ARI(truth, ps), "NMI": NMI(truth, ps),
                             "clusters": len(set(p) - {-1}), "noise_ratio": float(np.mean(p == -1)),
                             "noise_rate_active": float(np.mean(ps[truth == 1] == -1)),
                             "noise_rate_quiet": float(np.mean(ps[truth == 0] == -1)),
                             # the other project's way (noise left out). Undefined (NaN) when the remaining windows hold only one proxy class,
                             # e.g. all active windows are noise: ARI would then be 1.000 or 0.000 without meaning.
                             "ARI_excl_noise": ARI(truth[keep], ps[keep]) if len(set(truth[keep])) > 1 else np.nan,
                             "NMI_excl_noise": NMI(truth[keep], ps[keep]) if len(set(truth[keep])) > 1 else np.nan})
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(HERE, "t4_dbscan_table.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[["window_min", "IF", "features", "ARI", "NMI", "clusters", "noise_ratio", "noise_rate_active", "noise_rate_quiet",
             "ARI_excl_noise", "NMI_excl_noise"]].round(3).to_string(index=False))
    for ifv, fn in (("IF_ffill", "t4_table_dbscan_ffill.tex"), ("IF_drop", "t4_table_dbscan_drop.tex")):
        write_tex(R, ifv, fn)


def write_tex(R, ifv, fname):
    how = {"IF_ffill": "outlying samples replaced by the preceding value of the same link",
           "IF_drop": "outlying samples left out of the window statistics"}[ifv]
    g = lambda w, f, v: R[(R.window_min == w) & (R.features == f) & (R.IF == v)].iloc[0]
    best = {(f, v): R[(R.features == f) & (R.IF == v)].ARI.max() for f, _ in FEATS for v in ("noIF", ifv)}

    def cell(r, f, v):
        an = f"{r.ARI:.3f}/{r.NMI:.3f}"
        if abs(r.ARI - best[(f, v)]) < 5e-4:
            an = r"\textbf{" + an + "}"
        return f"{an} & {int(r.clusters)} & {r.noise_ratio:.3f}"

    L = [r"\begin{table*}[!t]", r"\centering",
         r"\caption{DBSCAN clustering of the long-term measurement (Building 5, 2026-11-21 to 11-27) with and without IF for "
         r"different window lengths. ARI/NMI are computed against a proxy label (weekday daytime = active; weekend daytime and night = quiet; "
         r"other windows not scored), with noise windows counted as one group. The number of detected clusters (without noise) and the "
         r"noise ratio over all windows are reported. With IF: " + how + r". Bold: highest ARI in each column.}",
         r"\label{tab:longterm_dbscan_if_" + ifv.split("_")[1] + "}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
         r"\renewcommand{\arraystretch}{1.15}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{c|ccc|ccc||ccc|ccc}", r"\toprule",
         r"\multirow{3}{*}{\textbf{\shortstack{Window\\{[}min{]}}}}",
         r"& \multicolumn{6}{c||}{\textbf{" + FEATS[0][1] + r"}}", r"& \multicolumn{6}{c}{\textbf{" + FEATS[1][1] + r"}} \\",
         r"\cline{2-13}",
         r"& \multicolumn{3}{c|}{\textbf{Without IF}}", r"& \multicolumn{3}{c||}{\textbf{With IF}}",
         r"& \multicolumn{3}{c|}{\textbf{Without IF}}", r"& \multicolumn{3}{c}{\textbf{With IF}} \\", r"\cline{2-13}",
         r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio}", r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio}",
         r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio}", r"& \textbf{ARI/NMI} & \textbf{Clusters} & \textbf{Noise ratio} \\",
         r"\midrule"]
    for w in WINDOWS_MIN:
        cells = [cell(g(w, f, v), f, v) for f, _ in FEATS for v in ("noIF", ifv)]
        L.append(f"{w:<2} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}%", "}", r"\vspace{1mm}", r"\end{table*}"]
    open(os.path.join(HERE, fname), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
